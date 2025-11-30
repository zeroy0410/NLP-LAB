#!/bin/bash
# 下载中英平行语料到数据盘

DATA_DIR="/root/autodl-tmp/zh_en_data"
mkdir -p $DATA_DIR
cd $DATA_DIR

echo "=== 下载中英平行语料 ==="

# 方案1: 下载 News Commentary 数据集 (较小，约30MB)
echo "下载 News Commentary v16 中英数据..."
wget -c "https://data.statmt.org/news-commentary/v16/training/news-commentary-v16.en-zh.tsv.gz" -O news_commentary.tsv.gz

if [ -f news_commentary.tsv.gz ]; then
    echo "解压并处理数据..."
    gunzip -k news_commentary.tsv.gz
    
    # 分离中英文
    cut -f1 news_commentary.tsv > train.en
    cut -f2 news_commentary.tsv > train.zh
    
    # 统计
    echo "数据统计:"
    wc -l train.zh train.en
    
    echo ""
    echo "数据保存到: $DATA_DIR"
    echo "  - train.zh: 中文"
    echo "  - train.en: 英文"
fi

echo ""
echo "=== 完成 ==="

