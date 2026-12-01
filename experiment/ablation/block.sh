#!/usr/bin/env bash
# Block ablation on Kuma: one job per variant of configs/experiment/ablation/block/, runs/ablation_block/<n>.
# Run it in tmux (it blocks until the jobs finish). Extra overrides are appended: block.sh trainer.max_epochs=2
cd "$(dirname "$0")/../.."
uv run brainage compute_node=kuma name=ablation_block \
    +experiment/ablation/block=conv,res,conv_x2,res_x2,resnet10,resnet18 "$@"
