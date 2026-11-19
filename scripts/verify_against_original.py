#!/usr/bin/env python3
"""Independent numerical parity check against original training model."""
import sys,argparse,importlib.util
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inform.model import load_checkpoint
from inform.features import build_time_features
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);a=p.parse_args()
model,ck=load_checkpoint(a.checkpoint)
spec=importlib.util.spec_from_file_location('training_source',Path(__file__).resolve().parents[1]/'research_archive/training/p03k_train_fmg2b_large_8corpus.py')
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
original=mod.MultiRegionInSARTransformer(len(ck['time_feature_names']),ck['model']['d_model'],ck['model']['heads'],ck['model']['layers'],ck['model']['ff_dim'],ck['model']['latent_dim'],ck['model']['dropout'])
original.load_state_dict(ck['state_dict']);original.eval()
dates=np.datetime64('2020-01-01')+np.arange(40)*np.timedelta64(12,'D')
f,n=build_time_features(dates,ck['time_periods_days']);of,on=mod.build_time_features(dates)
assert n==on and np.array_equal(f,of), 'time feature mismatch'
torch.manual_seed(7)
x=torch.randn(3,40);obs=torch.rand(3,40)>0.2;x[~obs]=0
with torch.inference_mode():
    a,b=model(x,torch.from_numpy(f).unsqueeze(0).expand(3,-1,-1),obs,obs)
    a0,b0=original(x,torch.from_numpy(of).unsqueeze(0).expand(3,-1,-1),obs,obs)
print('max_abs_reconstruction_diff',float((a-a0).abs().max()))
print('max_abs_embedding_diff',float((b-b0).abs().max()))
assert torch.allclose(a,a0,rtol=0,atol=1e-6)
assert torch.allclose(b,b0,rtol=0,atol=1e-6)
print('PARITY PASS')
