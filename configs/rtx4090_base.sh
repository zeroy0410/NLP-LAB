#!/bin/bash
# RTX 4090 优化训练配置 (Base Model)
# 24GB显存，可以使用较大的batch size

python train.py \
    --dataset wmt14 \
    --max_samples 500000 \
    --max_src_len 128 \
    --max_tgt_len 128 \
    --d_model 512 \
    --num_heads 8 \
    --num_layers 6 \
    --d_ff 2048 \
    --dropout 0.1 \
    --epochs 30 \
    --batch_size 128 \
    --lr 1e-4 \
    --warmup_steps 4000 \
    --grad_accum_steps 1 \
    --label_smoothing 0.1 \
    --use_amp \
    --use_triton \
    --output_dir checkpoints/base_rtx4090 \
    --num_workers 8

