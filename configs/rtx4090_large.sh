#!/bin/bash
# RTX 4090 优化训练配置 (Large Model)
# 更大的模型，使用梯度累积

python train.py \
    --dataset wmt14 \
    --max_samples 1000000 \
    --max_src_len 256 \
    --max_tgt_len 256 \
    --d_model 1024 \
    --num_heads 16 \
    --num_layers 6 \
    --d_ff 4096 \
    --dropout 0.1 \
    --epochs 20 \
    --batch_size 32 \
    --lr 7e-5 \
    --warmup_steps 8000 \
    --grad_accum_steps 4 \
    --label_smoothing 0.1 \
    --use_amp \
    --use_triton \
    --output_dir checkpoints/large_rtx4090 \
    --num_workers 8

