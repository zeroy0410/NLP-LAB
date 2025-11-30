"""
Transformer Decoder
"""

import torch
import torch.nn as nn
from typing import Optional

from .layers import TransformerDecoderLayer, PositionalEncoding


class TransformerDecoder(nn.Module):
    """
    Transformer Decoder
    
    由N个相同的TransformerDecoderLayer堆叠而成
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
            num_layers: Decoder层数
            d_model: 模型维度
            num_heads: 注意力头数
            d_ff: 前馈网络隐藏层维度
            vocab_size: 目标词表大小
            max_seq_len: 最大序列长度
            dropout: Dropout率
            activation: 激活函数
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
        
        # Decoder Layers
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(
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
        
        # Final Layer Norm
        self.norm = nn.LayerNorm(d_model) if pre_norm else nn.Identity()
        
        # Embedding缩放因子
        self.scale = d_model ** 0.5
    
    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            tgt: Target token IDs [batch, tgt_seq_len]
            memory: Encoder output [batch, src_seq_len, d_model]
            tgt_mask: Target padding mask
            memory_mask: Memory mask for cross-attention
        
        Returns:
            decoder_output: [batch, tgt_seq_len, d_model]
        """
        # Token Embedding + Positional Encoding
        x = self.embedding(tgt) * self.scale
        x = self.pos_encoding(x)
        
        # 通过所有Decoder层
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, memory_mask)
        
        # 最终Layer Norm
        x = self.norm(x)
        
        return x
    
    def create_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """
        创建target padding mask
        注意：causal mask在attention层内部处理
        
        Args:
            tgt: Target token IDs [batch, tgt_seq_len]
        
        Returns:
            mask: [batch, 1, 1, tgt_seq_len]
        """
        mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return mask.float()

