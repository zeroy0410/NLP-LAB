"""
机器翻译数据集处理
支持多种数据格式和tokenizer
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional, Dict, Any
import json
from pathlib import Path


class TranslationDataset(Dataset):
    """
    通用的翻译数据集类
    """
    
    def __init__(
        self,
        src_texts: List[str],
        tgt_texts: List[str],
        src_tokenizer,
        tgt_tokenizer,
        max_src_len: int = 128,
        max_tgt_len: int = 128
    ):
        """
        Args:
            src_texts: 源语言文本列表
            tgt_texts: 目标语言文本列表
            src_tokenizer: 源语言tokenizer
            tgt_tokenizer: 目标语言tokenizer
            max_src_len: 最大源序列长度
            max_tgt_len: 最大目标序列长度
        """
        assert len(src_texts) == len(tgt_texts), "Source and target must have same length"
        
        self.src_texts = src_texts
        self.tgt_texts = tgt_texts
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
    
    def __len__(self):
        return len(self.src_texts)
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        src_text = self.src_texts[idx]
        tgt_text = self.tgt_texts[idx]
        
        # Tokenize
        src_ids = self.src_tokenizer.encode(src_text)[:self.max_src_len]
        tgt_ids = self.tgt_tokenizer.encode(tgt_text)[:self.max_tgt_len]
        
        return {
            'src_ids': torch.tensor(src_ids, dtype=torch.long),
            'tgt_ids': torch.tensor(tgt_ids, dtype=torch.long),
            'src_text': src_text,
            'tgt_text': tgt_text
        }


class SimpleTokenizer:
    """
    简单的字符/词级别tokenizer
    用于快速测试和小规模实验
    """
    
    def __init__(
        self,
        texts: Optional[List[str]] = None,
        vocab: Optional[Dict[str, int]] = None,
        level: str = 'word',  # 'word' or 'char'
        min_freq: int = 1,
        max_vocab_size: int = 50000
    ):
        """
        Args:
            texts: 训练语料列表 (用于构建词表)
            vocab: 预定义词表
            level: tokenization级别
            min_freq: 最小词频
            max_vocab_size: 最大词表大小
        """
        self.level = level
        
        # 特殊token
        self.pad_token = '<pad>'
        self.bos_token = '<bos>'
        self.eos_token = '<eos>'
        self.unk_token = '<unk>'
        
        self.special_tokens = [self.pad_token, self.bos_token, self.eos_token, self.unk_token]
        
        if vocab is not None:
            self.token2id = vocab
        elif texts is not None:
            self.token2id = self._build_vocab(texts, min_freq, max_vocab_size)
        else:
            raise ValueError("Either texts or vocab must be provided")
        
        self.id2token = {v: k for k, v in self.token2id.items()}
        
        self.pad_id = self.token2id[self.pad_token]
        self.bos_id = self.token2id[self.bos_token]
        self.eos_id = self.token2id[self.eos_token]
        self.unk_id = self.token2id[self.unk_token]
    
    def _tokenize(self, text: str) -> List[str]:
        """分词"""
        if self.level == 'char':
            return list(text.strip())
        else:  # word level
            return text.strip().split()
    
    def _build_vocab(self, texts: List[str], min_freq: int, max_vocab_size: int) -> Dict[str, int]:
        """构建词表"""
        from collections import Counter
        
        counter = Counter()
        for text in texts:
            tokens = self._tokenize(text)
            counter.update(tokens)
        
        # 按频率排序
        sorted_tokens = sorted(counter.items(), key=lambda x: -x[1])
        
        # 构建词表
        vocab = {token: idx for idx, token in enumerate(self.special_tokens)}
        
        for token, freq in sorted_tokens:
            if freq < min_freq:
                break
            if len(vocab) >= max_vocab_size:
                break
            if token not in vocab:
                vocab[token] = len(vocab)
        
        return vocab
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """文本转ID序列"""
        tokens = self._tokenize(text)
        ids = [self.token2id.get(t, self.unk_id) for t in tokens]
        
        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]
        
        return ids
    
    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """ID序列转文本"""
        tokens = []
        for idx in ids:
            token = self.id2token.get(idx, self.unk_token)
            if skip_special_tokens and token in self.special_tokens:
                continue
            tokens.append(token)
        
        if self.level == 'char':
            return ''.join(tokens)
        else:
            return ' '.join(tokens)
    
    @property
    def vocab_size(self) -> int:
        return len(self.token2id)
    
    def save(self, path: str):
        """保存tokenizer"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'level': self.level,
                'vocab': self.token2id
            }, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'SimpleTokenizer':
        """加载tokenizer"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(vocab=data['vocab'], level=data['level'])


class BPETokenizer:
    """
    BPE (Byte Pair Encoding) Tokenizer
    使用sentencepiece库
    """
    
    def __init__(self, model_path: str):
        """
        Args:
            model_path: sentencepiece模型路径
        """
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(model_path)
        
        self.pad_id = self.sp.pad_id()
        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()
        self.unk_id = self.sp.unk_id()
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """文本转ID序列"""
        ids = self.sp.encode(text)
        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids
    
    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """ID序列转文本"""
        if skip_special_tokens:
            ids = [i for i in ids if i not in [self.pad_id, self.bos_id, self.eos_id]]
        return self.sp.decode(ids)
    
    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()
    
    @staticmethod
    def train(
        texts: List[str],
        vocab_size: int,
        model_prefix: str,
        model_type: str = 'bpe'
    ):
        """
        训练BPE模型
        
        Args:
            texts: 训练语料
            vocab_size: 词表大小
            model_prefix: 模型保存路径前缀
            model_type: 'bpe' or 'unigram'
        """
        import sentencepiece as spm
        import tempfile
        
        # 将文本写入临时文件
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            for text in texts:
                f.write(text.strip() + '\n')
            temp_path = f.name
        
        try:
            spm.SentencePieceTrainer.train(
                input=temp_path,
                model_prefix=model_prefix,
                vocab_size=vocab_size,
                model_type=model_type,
                pad_id=0,
                bos_id=1,
                eos_id=2,
                unk_id=3,
                character_coverage=1.0,
                num_threads=4
            )
        finally:
            os.unlink(temp_path)


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    DataLoader的collate函数
    处理变长序列的padding
    """
    # 获取最大长度
    max_src_len = max(item['src_ids'].size(0) for item in batch)
    max_tgt_len = max(item['tgt_ids'].size(0) for item in batch)
    
    batch_size = len(batch)
    
    # 初始化padded tensors
    src_ids = torch.zeros(batch_size, max_src_len, dtype=torch.long)
    tgt_ids = torch.zeros(batch_size, max_tgt_len, dtype=torch.long)
    
    src_texts = []
    tgt_texts = []
    
    for i, item in enumerate(batch):
        src_len = item['src_ids'].size(0)
        tgt_len = item['tgt_ids'].size(0)
        
        src_ids[i, :src_len] = item['src_ids']
        tgt_ids[i, :tgt_len] = item['tgt_ids']
        
        src_texts.append(item['src_text'])
        tgt_texts.append(item['tgt_text'])
    
    return {
        'src_ids': src_ids,
        'tgt_ids': tgt_ids,
        'src_texts': src_texts,
        'tgt_texts': tgt_texts
    }


def load_parallel_corpus(
    src_path: str,
    tgt_path: str,
    max_samples: Optional[int] = None
) -> Tuple[List[str], List[str]]:
    """
    加载平行语料
    
    Args:
        src_path: 源语言文件路径
        tgt_path: 目标语言文件路径
        max_samples: 最大样本数
    
    Returns:
        src_texts, tgt_texts
    """
    src_texts = []
    tgt_texts = []
    
    with open(src_path, 'r', encoding='utf-8') as f_src, \
         open(tgt_path, 'r', encoding='utf-8') as f_tgt:
        
        for i, (src_line, tgt_line) in enumerate(zip(f_src, f_tgt)):
            if max_samples and i >= max_samples:
                break
            
            src_text = src_line.strip()
            tgt_text = tgt_line.strip()
            
            if src_text and tgt_text:
                src_texts.append(src_text)
                tgt_texts.append(tgt_text)
    
    return src_texts, tgt_texts


def create_dataloaders(
    train_src: List[str],
    train_tgt: List[str],
    val_src: List[str],
    val_tgt: List[str],
    src_tokenizer,
    tgt_tokenizer,
    batch_size: int = 32,
    max_src_len: int = 128,
    max_tgt_len: int = 128,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练和验证的DataLoader
    """
    train_dataset = TranslationDataset(
        train_src, train_tgt, src_tokenizer, tgt_tokenizer, max_src_len, max_tgt_len
    )
    val_dataset = TranslationDataset(
        val_src, val_tgt, src_tokenizer, tgt_tokenizer, max_src_len, max_tgt_len
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


# ============== 示例数据集 ==============

def get_toy_dataset(lang_pair: str = 'zh-en') -> Tuple[List[str], List[str]]:
    """
    生成玩具数据集用于测试
    支持中英翻译
    
    Args:
        lang_pair: 'zh-en' (中->英) 或 'en-zh' (英->中)
    """
    import random
    
    # 中英对照数据
    pairs = [
        ("你好", "hello"),
        ("谢谢", "thank you"),
        ("再见", "goodbye"),
        ("早上好", "good morning"),
        ("晚安", "good night"),
        ("我", "I"),
        ("你", "you"),
        ("他", "he"),
        ("她", "she"),
        ("我们", "we"),
        ("他们", "they"),
        ("是", "is"),
        ("不是", "is not"),
        ("喜欢", "like"),
        ("爱", "love"),
        ("吃", "eat"),
        ("喝", "drink"),
        ("去", "go"),
        ("来", "come"),
        ("看", "see"),
        ("听", "hear"),
        ("说", "say"),
        ("学习", "study"),
        ("工作", "work"),
        ("睡觉", "sleep"),
        ("苹果", "apple"),
        ("水", "water"),
        ("书", "book"),
        ("电脑", "computer"),
        ("手机", "phone"),
        ("猫", "cat"),
        ("狗", "dog"),
        ("今天", "today"),
        ("明天", "tomorrow"),
        ("昨天", "yesterday"),
        ("很好", "very good"),
        ("非常", "very"),
        ("一", "one"),
        ("二", "two"),
        ("三", "three"),
        ("四", "four"),
        ("五", "five"),
        ("六", "six"),
        ("七", "seven"),
        ("八", "eight"),
        ("九", "nine"),
        ("十", "ten"),
    ]
    
    # 简单句子模板
    templates_zh_en = [
        ("我喜欢{}", "I like {}"),
        ("他是{}", "he is {}"),
        ("她喜欢{}", "she likes {}"),
        ("这是{}", "this is {}"),
        ("我有{}", "I have {}"),
        ("我想要{}", "I want {}"),
        ("我需要{}", "I need {}"),
        ("我看见{}", "I see {}"),
    ]
    
    src_texts = []
    tgt_texts = []
    
    # 生成简单词对
    for _ in range(2000):
        zh, en = random.choice(pairs)
        if lang_pair == 'zh-en':
            src_texts.append(zh)
            tgt_texts.append(en)
        else:
            src_texts.append(en)
            tgt_texts.append(zh)
    
    # 生成简单句子
    nouns_zh = ["苹果", "水", "书", "电脑", "猫", "狗"]
    nouns_en = ["apple", "water", "book", "computer", "cat", "dog"]
    
    for _ in range(3000):
        idx = random.randint(0, len(nouns_zh) - 1)
        template_zh, template_en = random.choice(templates_zh_en)
        
        zh_sent = template_zh.format(nouns_zh[idx])
        en_sent = template_en.format(nouns_en[idx])
        
        if lang_pair == 'zh-en':
            src_texts.append(zh_sent)
            tgt_texts.append(en_sent)
        else:
            src_texts.append(en_sent)
            tgt_texts.append(zh_sent)
    
    # 打乱顺序
    combined = list(zip(src_texts, tgt_texts))
    random.shuffle(combined)
    src_texts, tgt_texts = zip(*combined)
    
    return list(src_texts), list(tgt_texts)


def download_translation_dataset(
    dataset_name: str = 'translation2019zh',
    max_samples: Optional[int] = None,
    cache_dir: Optional[str] = None
) -> Tuple[List[str], List[str]]:
    """
    下载中英翻译数据集
    
    支持的数据集:
    - 'translation2019zh': 中英翻译数据集 (520万句对)
    - 'news_commentary': News Commentary中英数据
    - 'wmt19_zh_en': WMT19中英数据
    - 'opus100': OPUS-100多语言数据集
    
    Args:
        dataset_name: 数据集名称
        max_samples: 最大样本数
        cache_dir: 缓存目录
    
    Returns:
        (中文文本列表, 英文文本列表)
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Please install datasets: pip install datasets")
    
    src_texts = []
    tgt_texts = []
    
    print(f"Loading dataset: {dataset_name}...")
    
    try:
        if dataset_name == 'translation2019zh':
            # 中英翻译数据集 - 推荐使用
            dataset = load_dataset(
                'Helsinki-NLP/opus-100', 
                'en-zh',
                split='train',
                cache_dir=cache_dir,
                trust_remote_code=True
            )
            for i, item in enumerate(dataset):
                if max_samples and i >= max_samples:
                    break
                src_texts.append(item['translation']['zh'])
                tgt_texts.append(item['translation']['en'])
        
        elif dataset_name == 'news_commentary':
            dataset = load_dataset(
                'news_commentary', 
                'en-zh',
                split='train',
                cache_dir=cache_dir
            )
            for i, item in enumerate(dataset):
                if max_samples and i >= max_samples:
                    break
                src_texts.append(item['translation']['zh'])
                tgt_texts.append(item['translation']['en'])
        
        elif dataset_name == 'opus100':
            dataset = load_dataset(
                'opus100', 
                'en-zh',
                split='train',
                cache_dir=cache_dir
            )
            for i, item in enumerate(dataset):
                if max_samples and i >= max_samples:
                    break
                src_texts.append(item['translation']['zh'])
                tgt_texts.append(item['translation']['en'])
        
        elif dataset_name == 'wmt19':
            dataset = load_dataset(
                'wmt19', 
                'zh-en',
                split='train',
                cache_dir=cache_dir
            )
            for i, item in enumerate(dataset):
                if max_samples and i >= max_samples:
                    break
                src_texts.append(item['translation']['zh'])
                tgt_texts.append(item['translation']['en'])
        
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
            
    except Exception as e:
        print(f"Failed to download {dataset_name}: {e}")
        print("Falling back to toy dataset...")
        return get_toy_dataset('zh-en')
    
    print(f"Loaded {len(src_texts)} samples")
    return src_texts, tgt_texts


def load_local_parallel_corpus(
    zh_path: str,
    en_path: str,
    max_samples: Optional[int] = None
) -> Tuple[List[str], List[str]]:
    """
    从本地文件加载中英平行语料
    
    Args:
        zh_path: 中文文件路径 (每行一句)
        en_path: 英文文件路径 (每行一句)
        max_samples: 最大样本数
    
    Returns:
        (中文文本列表, 英文文本列表)
    """
    zh_texts = []
    en_texts = []
    
    with open(zh_path, 'r', encoding='utf-8') as f_zh, \
         open(en_path, 'r', encoding='utf-8') as f_en:
        
        for i, (zh_line, en_line) in enumerate(zip(f_zh, f_en)):
            if max_samples and i >= max_samples:
                break
            
            zh_text = zh_line.strip()
            en_text = en_line.strip()
            
            if zh_text and en_text:
                zh_texts.append(zh_text)
                en_texts.append(en_text)
    
    return zh_texts, en_texts


# 保留旧函数名以兼容
def download_wmt_dataset(
    language_pair: str = 'zh-en',
    split: str = 'train',
    max_samples: Optional[int] = None
) -> Tuple[List[str], List[str]]:
    """
    下载翻译数据集 (兼容旧接口)
    """
    if language_pair in ['zh-en', 'en-zh']:
        return download_translation_dataset('translation2019zh', max_samples)
    else:
        # 尝试加载其他语言对
        try:
            from datasets import load_dataset
            src_lang, tgt_lang = language_pair.split('-')
            dataset = load_dataset('wmt14', language_pair, split=split)
            
            src_texts = []
            tgt_texts = []
            for i, item in enumerate(dataset):
                if max_samples and i >= max_samples:
                    break
                src_texts.append(item['translation'][src_lang])
                tgt_texts.append(item['translation'][tgt_lang])
            return src_texts, tgt_texts
        except Exception as e:
            print(f"Failed to load dataset: {e}")
            return get_toy_dataset('zh-en')


if __name__ == "__main__":
    # 测试
    print("Testing dataset utilities...")
    
    # 生成玩具数据
    src_texts, tgt_texts = get_toy_dataset()
    print(f"Generated {len(src_texts)} samples")
    print(f"Example: '{src_texts[0]}' -> '{tgt_texts[0]}'")
    
    # 创建tokenizer
    src_tokenizer = SimpleTokenizer(src_texts, level='word')
    tgt_tokenizer = SimpleTokenizer(tgt_texts, level='word')
    print(f"Source vocab size: {src_tokenizer.vocab_size}")
    print(f"Target vocab size: {tgt_tokenizer.vocab_size}")
    
    # 测试encode/decode
    test_text = src_texts[0]
    encoded = src_tokenizer.encode(test_text)
    decoded = src_tokenizer.decode(encoded)
    print(f"Encode: '{test_text}' -> {encoded}")
    print(f"Decode: {encoded} -> '{decoded}'")
    
    # 创建dataset
    dataset = TranslationDataset(
        src_texts[:100], tgt_texts[:100],
        src_tokenizer, tgt_tokenizer
    )
    print(f"Dataset size: {len(dataset)}")
    
    # 测试DataLoader
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
    batch = next(iter(loader))
    print(f"Batch src shape: {batch['src_ids'].shape}")
    print(f"Batch tgt shape: {batch['tgt_ids'].shape}")
    
    print("✓ Dataset tests passed!")

