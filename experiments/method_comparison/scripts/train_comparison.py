"""Launch one of the 15 paired runs using the original five-species partitions."""
import argparse
import subprocess
import sys
from pathlib import Path

MODELS = {"full": "joint_species_head_gatedfusion_rc_lightconv",
          "global": "joint_species_head", "simple": "joint_mean_shared_linear"}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True, help="FungiORI src directory")
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--seed", type=int, choices=range(42,47), required=True)
    p.add_argument("--data-root", required=True, help="Directory containing near_only")
    p.add_argument("--encoder", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    full = a.model=="full"
    simple = a.model=="simple"
    script = "train_dnabert2_gatedfusion_joint_species.py" if full else "train_dnabert2_joint_species_aware.py"
    args = [sys.executable,str(a.src/script),"--data_root",a.data_root,"--neg_strategy","near_only",
            "--model_name_or_path",a.encoder,"--cfg",MODELS[a.model],"--seed",str(a.seed),
            "--output_dir",a.output,"--pooling","mean" if simple else "attention",
            "--head_type","shared_linear" if simple else "species_head",
            "--batch_size","1","--eval_batch_size","2","--grad_accum_steps","4",
            "--epochs","8","--patience","3","--max_length","320","--lr","2e-5",
            "--weight_decay","0.01","--warmup_ratio","0.06","--fp16","--gradient_checkpointing"]
    args += ["--local_module","rc_lightconv","--gate_type","vector"] if full else ["--token_module","none"]
    import os
    env=dict(os.environ,PYTHONHASHSEED=str(a.seed),CUBLAS_WORKSPACE_CONFIG=":4096:8",
             TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    subprocess.run(args,env=env,check=True)
