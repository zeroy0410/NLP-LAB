#!/usr/bin/env python
"""
准备本地中英平行语料用于训练
"""

import os
import sys
import random

DATA_DIR = "/root/autodl-tmp/zh_en_data"


def load_and_prepare_data(max_samples=None, min_len=5, max_len=150):
    """
    加载并预处理数据
    """
    zh_path = os.path.join(DATA_DIR, "train.zh")
    en_path = os.path.join(DATA_DIR, "train.en")
    
    if not os.path.exists(zh_path) or not os.path.exists(en_path):
        print(f"数据文件不存在，请先运行: bash scripts/download_data.sh")
        return None, None
    
    print(f"加载数据从: {DATA_DIR}")
    
    zh_texts = []
    en_texts = []
    
    with open(zh_path, 'r', encoding='utf-8') as f_zh, \
         open(en_path, 'r', encoding='utf-8') as f_en:
        
        for zh_line, en_line in zip(f_zh, f_en):
            zh = zh_line.strip()
            en = en_line.strip()
            
            # 过滤
            if not zh or not en:
                continue
            if len(zh) < min_len or len(en) < min_len:
                continue
            if len(zh) > max_len or len(en) > max_len:
                continue
            
            zh_texts.append(zh)
            en_texts.append(en)
    
    print(f"加载了 {len(zh_texts)} 条数据")
    
    # 打乱
    combined = list(zip(zh_texts, en_texts))
    random.shuffle(combined)
    
    if max_samples and len(combined) > max_samples:
        combined = combined[:max_samples]
    
    zh_texts, en_texts = zip(*combined)
    
    return list(zh_texts), list(en_texts)


def save_processed_data(zh_texts, en_texts, output_dir):
    """保存处理后的数据"""
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, 'train.zh'), 'w', encoding='utf-8') as f:
        for text in zh_texts:
            f.write(text + '\n')
    
    with open(os.path.join(output_dir, 'train.en'), 'w', encoding='utf-8') as f:
        for text in en_texts:
            f.write(text + '\n')
    
    print(f"数据保存到: {output_dir}")


if __name__ == "__main__":
    zh_texts, en_texts = load_and_prepare_data(max_samples=500000)
    
    if zh_texts:
        print(f"\n示例:")
        for i in range(min(5, len(zh_texts))):
            print(f"  ZH: {zh_texts[i][:50]}...")
            print(f"  EN: {en_texts[i][:50]}...")
            print()
        
        # 保存到NLP-LAB/data目录
        save_processed_data(zh_texts, en_texts, "/root/NLP-LAB/data")

