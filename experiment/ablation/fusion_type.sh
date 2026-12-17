#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
uv run brainage -m compute_node=kuma \
    name=ablation_fusion_type \
    checkpoints_dir=/scratch/vallado/brainage/runs \
    model/embedder=conv \
    model.embedder.fusion=early,late \
    model.embedder.encoder.widths=[16,32,64,128] \
    model.embedder.encoder.blocks=2 \
    model.embedder.encoder.embed_dim=128 \
    model.embedder.encoder.norm=group \
    model.head.hidden_dims=[] \
    model/optimizer=adamw \
    model.optimizer.lr=1e-4 \
    model.optimizer.weight_decay=0.3 \
    model.scheduler.T_max=100 \
    model.scheduler.warmup_epochs=10 \
    trainer.max_epochs=100 \
    trainer.gradient_clip_val=1.0 \
    trainer.accumulate_grad_batches=8
