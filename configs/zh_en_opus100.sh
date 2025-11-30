#!/bin/bash
# 中英翻译 - OPUS-100数据集 (较大规模)

python train.py \
    --dataset opus100 \
    --max_samples 200000 \
    --max_src_len 128 \
    --max_tgt_len 128 \
    --d_model 512 \
    --num_heads 8 \
    --num_layers 6 \
    --d_ff 2048 \
    --dropout 0.1 \
    --epochs 20 \
    --batch_size 64 \
    --lr 1e-4 \
    --warmup_steps 4000 \
    --grad_accum_steps 2 \
    --label_smoothing 0.1 \
    --use_amp \
    --use_triton \
    --output_dir checkpoints/zh_en_opus100 \
    --num_workers 8

