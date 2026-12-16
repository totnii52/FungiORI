"""Matched ablations on the original split or a paired exclusion refit on held-out chromosomes."""
import argparse, sys, os
from pathlib import Path

configs={'shared':'joint_shared_residual_mlp','ungated':'joint_species_head_rc_lightconv',
         'fixed':'joint_species_head_fixedmean_rc_lightconv','clean':'joint_species_head_gatedfusion_rc_lightconv'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=configs,required=True)
    p.add_argument('--seed',type=int,choices=range(42,47),required=True)
    for k in ['src','data','encoder','out']:
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.src.resolve()))
    os.environ.update(TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    import train_dnabert2_joint_species_aware as base
    import train_dnabert2_gatedfusion_joint_species as gf
    fusion=a.model in ('fixed','clean')
    if a.model=='fixed':
        # Instantiate the identical model to preserve shared initial weights. Bypass gate at every forward.
        def fixed(self,h_global,h_local,species_ids):
            g=h_global.new_full(h_global.shape,0.5)
            return 0.5*h_global+0.5*h_local,g
        gf.GatedFusion.forward=fixed
        # Unused gate parameters have no gradient. Never save a checkpoint labelled as learned fusion.
        import torch
        save=torch.save
        def save_fixed(obj,*args,**kwargs):
            if isinstance(obj,dict) and 'architecture' in obj:
                obj['architecture'].update(fusion='fixed_mean',gate_type='constant_0.5')
            return save(obj,*args,**kwargs)
        torch.save=save_fixed
    sys.argv=[sys.argv[0],'--data_root',str(a.data),'--neg_strategy','near_only','--model_name_or_path',str(a.encoder),
              '--cfg',configs[a.model],'--seed',str(a.seed),'--output_dir',str(a.out),'--pooling','attention',
              '--head_type','shared_residual_mlp' if a.model=='shared' else 'species_head','--batch_size','1',
              '--eval_batch_size','2','--grad_accum_steps','4','--epochs','8','--patience','3',
              '--max_length','320','--lr','2e-5','--weight_decay','0.01','--warmup_ratio','0.06',
              '--fp16','--gradient_checkpointing']
    sys.argv+=['--local_module','rc_lightconv','--gate_type','vector'] if fusion else ['--token_module','none' if a.model=='shared' else 'rc_lightconv']
    (gf if fusion else base).main()

if __name__=='__main__':
    main()
