#!/bin/bash
# 中英翻译 - 玩具数据集快速测试

python train.py \
    --dataset toy \
    --max_src_len 64 \
    --max_tgt_len 64 \
    --d_model 256 \
    --num_heads 4 \
    --num_layers 3 \
    --d_ff 1024 \
    --dropout 0.1 \
    --epochs 30 \
    --batch_size 64 \
    --lr 3e-4 \
    --warmup_steps 500 \
    --label_smoothing 0.1 \
    --use_amp \
    --use_triton \
    --output_dir checkpoints/zh_en_toy \
    --num_workers 4

