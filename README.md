# Transformer from Scratch - 中英机器翻译

从零实现的Transformer模型，用于**中文-英文机器翻译**任务。包含使用Triton实现的自定义Flash Attention算子。

## 特性

- 🚀 **Triton Flash Attention**: 使用Triton实现的高效attention算子，针对RTX 4090优化
- 🇨🇳 **中英翻译**: 专注于中文到英文的翻译任务
- 📦 **完整实现**: 包含Encoder、Decoder、位置编码、多头注意力、前馈网络等所有核心组件
- 🔧 **易于使用**: 提供训练、推理、评估的完整流程
- 📊 **训练工具**: 支持混合精度训练、梯度累积、学习率调度、TensorBoard可视化

## 项目结构

```
NLP-LAB/
├── transformer/
│   ├── __init__.py
│   ├── triton_attention.py    # Triton实现的Flash Attention
│   ├── layers.py              # 核心层组件
│   ├── encoder.py             # Transformer Encoder
│   ├── decoder.py             # Transformer Decoder
│   └── model.py               # 完整的Transformer模型
├── data/
│   ├── __init__.py
│   └── dataset.py             # 数据集处理
├── train.py                   # 训练脚本
├── inference.py               # 推理脚本
├── requirements.txt           # 依赖
└── README.md
```

## 安装

```bash
# 创建虚拟环境 (可选)
conda create -n transformer python=3.10
conda activate transformer

# 安装依赖
pip install -r requirements.txt
```

**依赖要求:**
- PyTorch >= 2.0.0
- Triton >= 2.1.0
- CUDA GPU (用于Triton加速)

## 快速开始

### 1. 训练模型

使用中英玩具数据集快速验证:

```bash
# 快速测试 (约5分钟)
bash configs/zh_en_toy.sh

# 或者直接运行
python train.py --dataset toy --epochs 10 --batch_size 32
```

使用OPUS-100中英翻译数据集:

```bash
# 正式训练
bash configs/zh_en_opus100.sh

# 或者手动指定参数
python train.py \
    --dataset opus100 \
    --max_samples 200000 \
    --epochs 20 \
    --batch_size 64 \
    --d_model 512 \
    --num_heads 8 \
    --num_layers 6 \
    --d_ff 2048 \
    --lr 1e-4 \
    --warmup_steps 4000 \
    --use_amp
```

支持的数据集:
- `toy`: 中英玩具数据集 (用于快速测试)
- `opus100`: OPUS-100中英平行语料
- `news_commentary`: News Commentary中英数据
- `wmt19`: WMT19中英数据
- `local`: 从本地文件加载 (需要 `data/train.zh` 和 `data/train.en`)

### 2. 推理

交互式翻译:

```bash
python inference.py --checkpoint checkpoints/checkpoint_best.pt --mode interactive
```

翻译文件:

```bash
python inference.py \
    --checkpoint checkpoints/checkpoint_best.pt \
    --mode translate \
    --input test.txt \
    --output translations.txt
```

### 3. 评估 BLEU 分数

```bash
python inference.py \
    --checkpoint checkpoints/checkpoint_best.pt \
    --mode evaluate \
    --input test.src \
    --reference test.ref
```

## 模型配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `d_model` | 512 | 模型维度 |
| `num_heads` | 8 | 注意力头数 |
| `num_layers` | 6 | Encoder/Decoder层数 |
| `d_ff` | 2048 | 前馈网络隐藏层维度 |
| `dropout` | 0.1 | Dropout率 |
| `max_seq_len` | 512 | 最大序列长度 |

## Triton Flash Attention

核心attention算子使用Triton实现，采用分块计算和online softmax算法：

```python
from transformer.triton_attention import triton_flash_attention

# 输入形状: [batch, heads, seq_len, head_dim]
q = torch.randn(2, 8, 128, 64, device='cuda')
k = torch.randn(2, 8, 128, 64, device='cuda')
v = torch.randn(2, 8, 128, 64, device='cuda')

# 计算attention
output = triton_flash_attention(q, k, v, causal=False)
```

**优势:**
- 内存效率: O(N) vs 标准attention的 O(N²)
- 计算速度: 通过分块减少内存访问
- 支持causal mask

## 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 20 | 训练轮数 |
| `--batch_size` | 32 | 批大小 |
| `--lr` | 1e-4 | 学习率 |
| `--warmup_steps` | 4000 | 预热步数 |
| `--grad_accum_steps` | 1 | 梯度累积步数 |
| `--label_smoothing` | 0.1 | 标签平滑 |
| `--use_amp` | True | 混合精度训练 |

## 使用自定义数据

```python
from transformer import Transformer
from data import SimpleTokenizer, TranslationDataset, collate_fn
from torch.utils.data import DataLoader

# 准备数据
src_texts = ["hello world", "how are you"]
tgt_texts = ["你好世界", "你好吗"]

# 创建tokenizer
src_tokenizer = SimpleTokenizer(src_texts, level='word')
tgt_tokenizer = SimpleTokenizer(tgt_texts, level='char')

# 创建数据集
dataset = TranslationDataset(src_texts, tgt_texts, src_tokenizer, tgt_tokenizer)
loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)

# 创建模型
model = Transformer(
    src_vocab_size=src_tokenizer.vocab_size,
    tgt_vocab_size=tgt_tokenizer.vocab_size,
    d_model=256,
    num_heads=4,
    num_encoder_layers=3,
    num_decoder_layers=3
).cuda()

# 训练...
```

## 参考

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer原论文
- [FlashAttention](https://arxiv.org/abs/2205.14135) - Flash Attention算法
- [Triton](https://triton-lang.org/) - OpenAI的GPU编程语言

## License

MIT License
