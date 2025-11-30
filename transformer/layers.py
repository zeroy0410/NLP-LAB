"""
Transformer核心层组件
包括：位置编码、多头注意力、前馈网络、Layer Normalization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

from .triton_attention import scaled_dot_product_attention


class PositionalEncoding(nn.Module):
    """
    正弦余弦位置编码
    来自论文 "Attention is All You Need"
    
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    
    def __init__(self, d_model: int, max_seq_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        
        # 计算div_term: 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        # 偶数位置使用sin，奇数位置使用cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 添加batch维度: [1, max_seq_len, d_model]
        pe = pe.unsqueeze(0)
        
        # 注册为buffer（不参与训练，但会被保存）
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]
        Returns:
            x + positional_encoding: [batch, seq_len, d_model]
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class LearnedPositionalEncoding(nn.Module):
    """
    可学习的位置编码
    """
    
    def __init__(self, d_model: int, max_seq_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Embedding(max_seq_len, d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]
        """
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        x = x + self.pe(positions)
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    使用自定义的Triton Flash Attention实现
    
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O
    where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
    """
    
    def __init__(
        self, 
        d_model: int, 
        num_heads: int, 
        dropout: float = 0.1,
        use_triton: bool = True
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_triton = use_triton
        
        # 投影矩阵
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        
        self.dropout = nn.Dropout(dropout)
        
        # 初始化
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Xavier初始化"""
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.xavier_uniform_(self.W_k.weight)
        nn.init.xavier_uniform_(self.W_v.weight)
        nn.init.xavier_uniform_(self.W_o.weight)
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        causal: bool = False
    ) -> torch.Tensor:
        """
        Args:
            query: [batch, seq_len_q, d_model]
            key: [batch, seq_len_k, d_model]
            value: [batch, seq_len_k, d_model]
            mask: Optional attention mask
            causal: 是否使用causal mask (用于decoder self-attention)
        
        Returns:
            output: [batch, seq_len_q, d_model]
        """
        batch_size = query.size(0)
        
        # 线性投影
        Q = self.W_q(query)  # [batch, seq_len_q, d_model]
        K = self.W_k(key)    # [batch, seq_len_k, d_model]
        V = self.W_v(value)  # [batch, seq_len_k, d_model]
        
        # 重塑为多头格式: [batch, heads, seq_len, head_dim]
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled Dot-Product Attention
        attn_output = scaled_dot_product_attention(
            Q, K, V, 
            mask=mask, 
            causal=causal,
            use_triton=self.use_triton
        )
        
        # 重塑回原始形状: [batch, seq_len_q, d_model]
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        
        # 输出投影
        output = self.W_o(attn_output)
        output = self.dropout(output)
        
        return output


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network
    
    FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
    
    或者使用GELU激活（更现代的选择）:
    FFN(x) = GELU(xW_1 + b_1)W_2 + b_2
    """
    
    def __init__(
        self, 
        d_model: int, 
        d_ff: int, 
        dropout: float = 0.1,
        activation: str = 'gelu'
    ):
        super().__init__()
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'gelu':
            self.activation = F.gelu
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]
        Returns:
            output: [batch, seq_len, d_model]
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization
    比标准LayerNorm更快，效果相近
    
    RMSNorm(x) = x / RMS(x) * g
    where RMS(x) = sqrt(mean(x^2))
    """
    
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class PreNormResidual(nn.Module):
    """
    Pre-normalization残差连接
    比原始Transformer的Post-norm更稳定
    
    output = x + sublayer(norm(x))
    """
    
    def __init__(self, d_model: int, sublayer: nn.Module, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.sublayer = sublayer
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return x + self.dropout(self.sublayer(self.norm(x), *args, **kwargs))


class PostNormResidual(nn.Module):
    """
    Post-normalization残差连接（原始Transformer）
    
    output = norm(x + sublayer(x))
    """
    
    def __init__(self, d_model: int, sublayer: nn.Module, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.sublayer = sublayer
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.norm(x + self.dropout(self.sublayer(x, *args, **kwargs)))


class TransformerEncoderLayer(nn.Module):
    """
    Transformer Encoder层
    
    组成:
    1. Multi-Head Self-Attention
    2. Feed-Forward Network
    每个子层都有残差连接和Layer Normalization
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = 'gelu',
        pre_norm: bool = True,
        use_triton: bool = True
    ):
        super().__init__()
        
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout, use_triton)
        self.ffn = FeedForward(d_model, d_ff, dropout, activation)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        self.pre_norm = pre_norm
    
    def forward(
        self, 
        x: torch.Tensor, 
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]
            src_mask: Optional source mask for padding
        
        Returns:
            output: [batch, seq_len, d_model]
        """
        if self.pre_norm:
            # Pre-norm: norm -> sublayer -> residual
            x = x + self.dropout1(self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), mask=src_mask))
            x = x + self.dropout2(self.ffn(self.norm2(x)))
        else:
            # Post-norm: sublayer -> residual -> norm
            x = self.norm1(x + self.dropout1(self.self_attn(x, x, x, mask=src_mask)))
            x = self.norm2(x + self.dropout2(self.ffn(x)))
        
        return x


class TransformerDecoderLayer(nn.Module):
    """
    Transformer Decoder层
    
    组成:
    1. Masked Multi-Head Self-Attention (causal)
    2. Multi-Head Cross-Attention (encoder-decoder attention)
    3. Feed-Forward Network
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = 'gelu',
        pre_norm: bool = True,
        use_triton: bool = True
    ):
        super().__init__()
        
        # 自注意力（带causal mask）
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout, use_triton)
        # 交叉注意力
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout, use_triton)
        # 前馈网络
        self.ffn = FeedForward(d_model, d_ff, dropout, activation)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
        self.pre_norm = pre_norm
    
    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Decoder input [batch, tgt_seq_len, d_model]
            memory: Encoder output [batch, src_seq_len, d_model]
            tgt_mask: Target mask (for padding)
            memory_mask: Memory mask (for cross-attention padding)
        
        Returns:
            output: [batch, tgt_seq_len, d_model]
        """
        if self.pre_norm:
            # Masked self-attention (causal)
            x_norm = self.norm1(x)
            x = x + self.dropout1(self.self_attn(x_norm, x_norm, x_norm, mask=tgt_mask, causal=True))
            
            # Cross-attention
            x_norm = self.norm2(x)
            x = x + self.dropout2(self.cross_attn(x_norm, memory, memory, mask=memory_mask))
            
            # Feed-forward
            x = x + self.dropout3(self.ffn(self.norm3(x)))
        else:
            # Post-norm
            x = self.norm1(x + self.dropout1(self.self_attn(x, x, x, mask=tgt_mask, causal=True)))
            x = self.norm2(x + self.dropout2(self.cross_attn(x, memory, memory, mask=memory_mask)))
            x = self.norm3(x + self.dropout3(self.ffn(x)))
        
        return x

