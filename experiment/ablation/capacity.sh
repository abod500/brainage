#!/usr/bin/env bash
cd "$(dirname "$0")/../.."

uv run brainage -m compute_node=kuma \
    name=ablation_capacity \
    metrics=null \
    seed=0 \
    'channels=[R1,MT,R2s]' \
    data.resol=1.0 \
    model/embedder=conv \
    model.embedder.fusion=early \
    'model.embedder.encoder.widths=[4,8,16,32],[8,16,32,64],[16,32,64,128],[32,64,128,256],[64,128,256,512]' \
    model.embedder.encoder.blocks=2 \
    model.embedder.encoder.embed_dim=128 \
    model.embedder.encoder.norm=group \
    'model.head.hidden_dims=[]' \
    model/optimizer=adamw \
    model.optimizer.lr=0.0001 \
    model.optimizer.weight_decay=0.3 \
    model.scheduler.T_max=100 \
    model.scheduler.warmup_epochs=10 \
    trainer.max_epochs=100 \
    trainer.gradient_clip_val=1.0 \
    trainer.accumulate_grad_batches=8 \
    trainer/logger=csv \
    "$@"
