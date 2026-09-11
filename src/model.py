from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class MaskedAttentionPool(nn.Module):
    """
    Masked attention pooling.

    Standard mode:
        pooled = module(x, mask)

    Interpretation mode:
        pooled, attention_weights = module(
            x,
            mask,
            return_attention=True,
        )

    attention_weights shape: [batch_size, token_length]
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        return_attention: bool = False,
    ):
        # x: [B, T, H]; mask: [B, T], 1 for valid tokens.
        scores = self.score(x).squeeze(-1)
        scores = scores.masked_fill(
            mask == 0,
            torch.finfo(scores.dtype).min,
        )

        # [B, T]
        weights = torch.softmax(scores, dim=-1)

        # [B, H]
        pooled = torch.sum(
            x * weights.unsqueeze(-1),
            dim=1,
        )

        if return_attention:
            return pooled, weights

        return pooled


class MultiPool(nn.Module):
    """
    CLS + mean + max + attention pooling.

    return_attention=True exposes only the weights from the attention-pooling
    sub-branch. CLS, mean and max pooling still contribute to the final vector.
    """

    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.attn_pool = MaskedAttentionPool(hidden_size)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        return_attention: bool = False,
    ):
        mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)
        denom = mask_f.sum(dim=1).clamp_min(1.0)

        mean_pool = (x * mask_f).sum(dim=1) / denom

        max_pool = x.masked_fill(
            mask.unsqueeze(-1) == 0,
            torch.finfo(x.dtype).min,
        ).max(dim=1).values

        cls_pool = x[:, 0, :]

        if return_attention:
            attn_pool, attn_weights = self.attn_pool(
                x,
                mask,
                return_attention=True,
            )
        else:
            attn_pool = self.attn_pool(
                x,
                mask,
                return_attention=False,
            )
            attn_weights = None

        pooled = self.proj(
            torch.cat(
                [cls_pool, mean_pool, max_pool, attn_pool],
                dim=-1,
            )
        )

        if return_attention:
            return pooled, attn_weights

        return pooled


class LightConvBlock(nn.Module):
    """Depthwise separable 1D convolution over DNABERT token representations."""

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size,
            padding=padding,
            groups=hidden_size,
        )
        self.pointwise = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=1,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        residual = x
        x = x.transpose(1, 2)
        x = self.depthwise(x)
        x = self.pointwise(x).transpose(1, 2)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.norm(x + residual)
        x = x * mask.unsqueeze(-1).to(dtype=x.dtype)
        return x


class GatedFusion(nn.Module):
    """
    Feature-level fusion of DNABERT and local-convolution branches.

    fusion_gate shape: [batch_size, hidden_size].
    This gate is feature-dimensional, not token-position attention.
    """

    def __init__(
        self,
        hidden_size: int,
        species_emb_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dna_proj = nn.Linear(hidden_size, hidden_size)
        self.conv_proj = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 2 + species_emb_dim, hidden_size),
            nn.Sigmoid(),
        )
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        dna_pool: torch.Tensor,
        conv_pool: torch.Tensor,
        species_emb: torch.Tensor,
        return_gate: bool = False,
    ):
        d = self.dna_proj(dna_pool)
        c = self.conv_proj(conv_pool)

        gate = self.gate(
            torch.cat(
                [d, c, species_emb],
                dim=-1,
            )
        )

        fused = self.out(
            gate * d + (1.0 - gate) * c
        )

        if return_gate:
            return fused, gate

        return fused


def load_dnabert2(model_name_or_path: str) -> nn.Module:
    try:
        config = AutoConfig.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )
        return AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            config=config,
        )
    except Exception:
        # DNABERT-2 official README notes that for some newer Transformers
        # versions loading via BertConfig is safer.
        from transformers.models.bert.configuration_bert import BertConfig

        config = BertConfig.from_pretrained(model_name_or_path)
        return AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            config=config,
        )


def infer_lora_target_modules(model: nn.Module) -> List[str]:
    preferred = [
        "Wqkv",
        "query_key_value",
        "query",
        "key",
        "value",
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "dense",
        "fc1",
        "fc2",
        "up_proj",
        "down_proj",
    ]

    found = set()

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in preferred:
                found.add(leaf)

    if found:
        return [x for x in preferred if x in found]

    return ["query", "value"]


def maybe_apply_lora(
    encoder: nn.Module,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_targets: str = "auto",
) -> nn.Module:
    if lora_r <= 0:
        for parameter in encoder.parameters():
            parameter.requires_grad = False
        return encoder

    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "Please install peft to use LoRA: pip install peft"
        ) from exc

    if lora_targets == "auto":
        targets = infer_lora_target_modules(encoder)
    else:
        targets = [
            x.strip()
            for x in lora_targets.split(",")
            if x.strip()
        ]

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=targets,
    )

    model = get_peft_model(
        encoder,
        config,
    )

    try:
        model.print_trainable_parameters()
    except Exception:
        pass

    return model


class DNABERT2LoRALightConvORI(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        num_species: int,
        dropout: float = 0.15,
        conv_kernel_size: int = 7,
        conv_layers: int = 1,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_targets: str = "auto",
        species_delta_weight: float = 1.0,
        aux_species_loss_weight: float = 0.0,
    ):
        super().__init__()

        self.encoder = load_dnabert2(model_name_or_path)
        self.encoder = maybe_apply_lora(
            self.encoder,
            lora_r,
            lora_alpha,
            lora_dropout,
            lora_targets,
        )

        cfg = getattr(self.encoder, "config", None)
        hidden_size = getattr(cfg, "hidden_size", None)

        if hidden_size is None:
            base_model = getattr(self.encoder, "base_model", None)
            base_config = getattr(base_model, "config", None)
            hidden_size = getattr(base_config, "hidden_size", None)

        if hidden_size is None:
            raise RuntimeError(
                "Could not infer hidden_size from the DNABERT2 encoder."
            )

        self.hidden_size = int(hidden_size)
        self.num_species = int(num_species)
        self.species_delta_weight = float(species_delta_weight)
        self.aux_species_loss_weight = float(aux_species_loss_weight)

        species_emb_dim = min(
            64,
            max(8, self.hidden_size // 16),
        )

        self.species_embedding = nn.Embedding(
            num_species,
            species_emb_dim,
        )

        self.raw_pool = MultiPool(
            self.hidden_size,
            dropout,
        )

        self.conv_blocks = nn.ModuleList(
            [
                LightConvBlock(
                    self.hidden_size,
                    conv_kernel_size,
                    dropout,
                )
                for _ in range(max(1, conv_layers))
            ]
        )

        self.conv_pool = MultiPool(
            self.hidden_size,
            dropout,
        )

        self.fusion = GatedFusion(
            self.hidden_size,
            species_emb_dim,
            dropout,
        )

        self.classifier_shared = nn.Sequential(
            nn.Linear(
                self.hidden_size + species_emb_dim,
                self.hidden_size // 2,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                self.hidden_size // 2,
                1,
            ),
        )

        self.classifier_species_delta = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        self.hidden_size,
                        self.hidden_size // 4,
                    ),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(
                        self.hidden_size // 4,
                        1,
                    ),
                )
                for _ in range(num_species)
            ]
        )

        self.species_classifier = nn.Linear(
            self.hidden_size,
            num_species,
        )

    def _encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        try:
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        except TypeError:
            outputs = self.encoder(input_ids)

        if isinstance(outputs, tuple):
            hidden = outputs[0]
        else:
            hidden = outputs.last_hidden_state

        return hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        species_id: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        pos_weight: Optional[torch.Tensor] = None,
        return_explain: bool = False,
    ) -> dict:
        """
        Standard mode:
            out = model(...)

        Interpretation mode:
            out = model(..., return_explain=True)

        Additional keys in interpretation mode:
            raw_attention/global_attention: [B, T]
            conv_attention/local_attention: [B, T]
            fusion_gate: [B, H]
        """
        mask = attention_mask.long()

        hidden = self._encode(
            input_ids,
            attention_mask,
        )

        if return_explain:
            raw_pooled, raw_attention = self.raw_pool(
                hidden,
                mask,
                return_attention=True,
            )
        else:
            raw_pooled = self.raw_pool(
                hidden,
                mask,
                return_attention=False,
            )
            raw_attention = None

        conv_hidden = hidden

        for block in self.conv_blocks:
            conv_hidden = block(
                conv_hidden,
                mask,
            )

        if return_explain:
            conv_pooled, conv_attention = self.conv_pool(
                conv_hidden,
                mask,
                return_attention=True,
            )
        else:
            conv_pooled = self.conv_pool(
                conv_hidden,
                mask,
                return_attention=False,
            )
            conv_attention = None

        sp_emb = self.species_embedding(species_id)

        if return_explain:
            fused, fusion_gate = self.fusion(
                raw_pooled,
                conv_pooled,
                sp_emb,
                return_gate=True,
            )
        else:
            fused = self.fusion(
                raw_pooled,
                conv_pooled,
                sp_emb,
                return_gate=False,
            )
            fusion_gate = None

        shared_logits = self.classifier_shared(
            torch.cat(
                [fused, sp_emb],
                dim=-1,
            )
        ).squeeze(-1)

        delta_logits = torch.zeros_like(shared_logits)

        for sp in range(self.num_species):
            idx = species_id == sp

            if idx.any():
                delta_logits[idx] = self.classifier_species_delta[sp](
                    fused[idx]
                ).squeeze(-1)

        logits = (
            shared_logits
            + self.species_delta_weight * delta_logits
        )

        out = {
            "logits": logits,
            "shared_logits": shared_logits,
            "delta_logits": delta_logits,
        }

        if return_explain:
            # Architecture-oriented names.
            out["raw_attention"] = raw_attention
            out["conv_attention"] = conv_attention

            # Figure/export-oriented aliases.
            out["global_attention"] = raw_attention
            out["local_attention"] = conv_attention

            out["fusion_gate"] = fusion_gate

        if labels is not None:
            labels = labels.float()

            if pos_weight is not None:
                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    labels,
                    pos_weight=pos_weight.to(logits.device),
                )
            else:
                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    labels,
                )

            if self.aux_species_loss_weight > 0:
                sp_logits = self.species_classifier(
                    fused.detach()
                    if self.aux_species_loss_weight < 0
                    else fused
                )

                sp_loss = F.cross_entropy(
                    sp_logits,
                    species_id,
                )

                loss = (
                    loss
                    + abs(self.aux_species_loss_weight) * sp_loss
                )

                out["species_loss"] = sp_loss

            out["loss"] = loss

        return out
