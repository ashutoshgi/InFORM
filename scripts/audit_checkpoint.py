#!/usr/bin/env python3
import argparse,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inform.model import load_checkpoint
p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);a=p.parse_args()
model,payload=load_checkpoint(a.checkpoint)
print('stage',payload.get('stage'),'epoch',payload.get('epoch'),'best_epoch',payload.get('best_epoch'))
print('loss',payload.get('best_validation_loss'))
print('parameters',sum(p.numel() for p in model.parameters()))
print('embedding_dim',payload['model']['latent_dim'])
print('SHA256',hashlib.sha256(a.checkpoint.read_bytes()).hexdigest())
