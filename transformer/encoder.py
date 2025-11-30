"""
Transformer Encoder
"""

import torch
import torch.nn as nn
from typing import Optional

from .layers import TransformerEncoderLayer, PositionalEncoding


class TransformerEncoder(nn.Module):
    """
    Transformer Encoder
    
    由N个相同的TransformerEncoderLayer堆叠而成
    """
    
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        vocab_size: int,
        max_seq_len: int = 5000,
        dropout: float = 0.1,
        activation: str = 'gelu',
        pre_norm: bool = True,
        use_triton: bool = True,
        pad_idx: int = 0
    ):
        """
        Args:
            num_layers: Encoder层数
            d_model: 模型维度
            num_heads: 注意力头数
            d_ff: 前馈网络隐藏层维度
            vocab_size: 词表大小
            max_seq_len: 最大序列长度
            dropout: Dropout率
            activation: 激活函数 ('relu' or 'gelu')
            pre_norm: 是否使用Pre-norm
            use_triton: 是否使用Triton加速
            pad_idx: Padding token的索引
        """
        super().__init__()
        
        self.d_model = d_model
        self.pad_idx = pad_idx
        
        # Token Embedding
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        
        # Positional Encoding
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Encoder Layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout,
                activation=activation,
                pre_norm=pre_norm,
                use_triton=use_triton
            )
            for _ in range(num_layers)
        ])
        
        # Final Layer Norm (如果使用pre_norm)
        self.norm = nn.LayerNorm(d_model) if pre_norm else nn.Identity()
        
        # Embedding缩放因子
        self.scale = d_model ** 0.5
    
    def forward(
        self, 
        src: torch.Tensor, 
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            src: Source token IDs [batch, src_seq_len]
            src_mask: Source mask for padding [batch, 1, 1, src_seq_len]
        
        Returns:
            encoder_output: [batch, src_seq_len, d_model]
        """
        # Token Embedding + Positional Encoding
        x = self.embedding(src) * self.scale
        x = self.pos_encoding(x)
        
        # 通过所有Encoder层
        for layer in self.layers:
            x = layer(x, src_mask)
        
        # 最终Layer Norm
        x = self.norm(x)
        
        return x
    
    def create_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """
        创建source padding mask
        
        Args:
            src: Source token IDs [batch, src_seq_len]
        
        Returns:
            mask: [batch, 1, 1, src_seq_len] - 1表示有效位置，0表示padding
        """
        # [batch, src_seq_len]
        mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return mask.float()

