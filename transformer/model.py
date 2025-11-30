"""
完整的Transformer模型 (用于机器翻译)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .encoder import TransformerEncoder
from .decoder import TransformerDecoder


class Transformer(nn.Module):
    """
    完整的Transformer模型
    
    用于Seq2Seq任务（如机器翻译）
    
    架构:
    - Encoder: 处理源序列
    - Decoder: 生成目标序列
    - 共享或独立的词嵌入
    - 输出投影层
    """
    
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        d_ff: int = 2048,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        activation: str = 'gelu',
        pre_norm: bool = True,
        use_triton: bool = True,
        share_embeddings: bool = False,
        tie_output_embeddings: bool = True,
        pad_idx: int = 0
    ):
        """
        Args:
            src_vocab_size: 源语言词表大小
            tgt_vocab_size: 目标语言词表大小
            d_model: 模型维度 (必须能被num_heads整除)
            num_heads: 注意力头数
            num_encoder_layers: Encoder层数
            num_decoder_layers: Decoder层数
            d_ff: 前馈网络隐藏层维度
            max_seq_len: 最大序列长度
            dropout: Dropout率
            activation: 激活函数 ('relu' or 'gelu')
            pre_norm: 是否使用Pre-norm
            use_triton: 是否使用Triton加速attention
            share_embeddings: Encoder和Decoder是否共享词嵌入 (适用于同一语言)
            tie_output_embeddings: 是否将输出层权重与decoder embedding绑定
            pad_idx: Padding token索引
        """
        super().__init__()
        
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        self.pad_idx = pad_idx
        
        # Encoder
        self.encoder = TransformerEncoder(
            num_layers=num_encoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            vocab_size=src_vocab_size,
            max_seq_len=max_seq_len,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
            use_triton=use_triton,
            pad_idx=pad_idx
        )
        
        # Decoder
        self.decoder = TransformerDecoder(
            num_layers=num_decoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            vocab_size=tgt_vocab_size,
            max_seq_len=max_seq_len,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
            use_triton=use_triton,
            pad_idx=pad_idx
        )
        
        # 输出投影层
        self.output_projection = nn.Linear(d_model, tgt_vocab_size, bias=False)
        
        # 共享Embedding (如果需要)
        if share_embeddings:
            assert src_vocab_size == tgt_vocab_size, \
                "Cannot share embeddings with different vocab sizes"
            self.decoder.embedding.weight = self.encoder.embedding.weight
        
        # 绑定输出层权重与decoder embedding
        if tie_output_embeddings:
            self.output_projection.weight = self.decoder.embedding.weight
        
        # 初始化参数
        self._init_parameters()
    
    def _init_parameters(self):
        """Xavier初始化"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            src: Source token IDs [batch, src_seq_len]
            tgt: Target token IDs [batch, tgt_seq_len]
            src_mask: Source padding mask
            tgt_mask: Target padding mask
        
        Returns:
            logits: [batch, tgt_seq_len, tgt_vocab_size]
        """
        # 自动创建mask
        if src_mask is None:
            src_mask = self.create_src_mask(src)
        if tgt_mask is None:
            tgt_mask = self.create_tgt_mask(tgt)
        
        # Encoder
        memory = self.encoder(src, src_mask)
        
        # Decoder
        decoder_output = self.decoder(tgt, memory, tgt_mask, src_mask)
        
        # 输出投影
        logits = self.output_projection(decoder_output)
        
        return logits
    
    def encode(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        只运行Encoder
        
        Args:
            src: [batch, src_seq_len]
            src_mask: Optional mask
        
        Returns:
            encoder_output: [batch, src_seq_len, d_model]
        """
        if src_mask is None:
            src_mask = self.create_src_mask(src)
        return self.encoder(src, src_mask)
    
    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        只运行Decoder
        
        Args:
            tgt: [batch, tgt_seq_len]
            memory: Encoder output [batch, src_seq_len, d_model]
            tgt_mask: Optional target mask
            memory_mask: Optional memory mask
        
        Returns:
            logits: [batch, tgt_seq_len, tgt_vocab_size]
        """
        if tgt_mask is None:
            tgt_mask = self.create_tgt_mask(tgt)
        
        decoder_output = self.decoder(tgt, memory, tgt_mask, memory_mask)
        logits = self.output_projection(decoder_output)
        return logits
    
    def create_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """创建source padding mask"""
        return self.encoder.create_src_mask(src)
    
    def create_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """创建target padding mask"""
        return self.decoder.create_tgt_mask(tgt)
    
    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_length: int = 100,
        bos_idx: int = 1,
        eos_idx: int = 2,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        num_beams: int = 1
    ) -> torch.Tensor:
        """
        自回归生成
        
        Args:
            src: Source token IDs [batch, src_seq_len]
            max_length: 最大生成长度
            bos_idx: Begin-of-sequence token索引
            eos_idx: End-of-sequence token索引
            temperature: 采样温度
            top_k: Top-k采样
            top_p: Top-p (nucleus) 采样
            num_beams: Beam search的beam数 (1表示贪婪解码)
        
        Returns:
            generated: [batch, generated_seq_len]
        """
        self.eval()
        batch_size = src.size(0)
        device = src.device
        
        # Encode source
        src_mask = self.create_src_mask(src)
        memory = self.encode(src, src_mask)
        
        if num_beams > 1:
            return self._beam_search(memory, src_mask, max_length, bos_idx, eos_idx, num_beams)
        
        # 初始化目标序列（从BOS token开始）
        generated = torch.full((batch_size, 1), bos_idx, dtype=torch.long, device=device)
        
        # 自回归生成
        for _ in range(max_length - 1):
            # Decode
            logits = self.decode(generated, memory, memory_mask=src_mask)
            
            # 获取最后一个token的logits
            next_token_logits = logits[:, -1, :] / temperature
            
            # Top-k filtering
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            # Top-p filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = float('-inf')
            
            # 采样或贪婪选择
            if temperature > 0:
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_token_logits.argmax(dim=-1, keepdim=True)
            
            # 拼接
            generated = torch.cat([generated, next_token], dim=1)
            
            # 检查是否所有序列都已生成EOS
            if (next_token == eos_idx).all():
                break
        
        return generated
    
    def _beam_search(
        self,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        max_length: int,
        bos_idx: int,
        eos_idx: int,
        num_beams: int
    ) -> torch.Tensor:
        """
        Beam Search解码
        """
        batch_size = memory.size(0)
        device = memory.device
        
        # 扩展memory以适应beam search
        memory = memory.unsqueeze(1).repeat(1, num_beams, 1, 1)
        memory = memory.view(batch_size * num_beams, memory.size(2), memory.size(3))
        
        if memory_mask is not None:
            memory_mask = memory_mask.unsqueeze(1).repeat(1, num_beams, 1, 1, 1)
            memory_mask = memory_mask.view(batch_size * num_beams, *memory_mask.shape[2:])
        
        # 初始化beams
        beam_scores = torch.zeros(batch_size, num_beams, device=device)
        beam_scores[:, 1:] = float('-inf')  # 初始时只有第一个beam有效
        
        # 初始化序列
        generated = torch.full((batch_size * num_beams, 1), bos_idx, dtype=torch.long, device=device)
        
        # 标记哪些beam已完成
        done = torch.zeros(batch_size, num_beams, dtype=torch.bool, device=device)
        
        for step in range(max_length - 1):
            # Decode
            logits = self.decode(generated, memory, memory_mask=memory_mask)
            next_token_logits = logits[:, -1, :]  # [batch*beams, vocab]
            
            vocab_size = next_token_logits.size(-1)
            next_token_logits = next_token_logits.view(batch_size, num_beams, vocab_size)
            
            # 计算分数
            next_scores = F.log_softmax(next_token_logits, dim=-1)
            next_scores = beam_scores.unsqueeze(-1) + next_scores  # [batch, beams, vocab]
            
            # 展平并选择top-k
            next_scores = next_scores.view(batch_size, -1)  # [batch, beams*vocab]
            next_scores, next_tokens = torch.topk(next_scores, num_beams, dim=-1)
            
            # 计算beam索引和token索引
            beam_idx = next_tokens // vocab_size
            token_idx = next_tokens % vocab_size
            
            # 更新beams
            beam_scores = next_scores
            
            # 重新排列generated序列
            batch_beam_idx = beam_idx + torch.arange(batch_size, device=device).unsqueeze(1) * num_beams
            generated = generated[batch_beam_idx.view(-1)]
            generated = torch.cat([generated, token_idx.view(-1, 1)], dim=-1)
            
            # 检查完成
            done = done | (token_idx == eos_idx)
            if done.all():
                break
        
        # 选择每个batch的最佳序列
        best_idx = beam_scores.argmax(dim=-1)
        batch_idx = torch.arange(batch_size, device=device) * num_beams + best_idx
        generated = generated[batch_idx]
        
        return generated
    
    def count_parameters(self) -> int:
        """计算模型参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def __repr__(self):
        return (
            f"Transformer(\n"
            f"  src_vocab_size={self.src_vocab_size},\n"
            f"  tgt_vocab_size={self.tgt_vocab_size},\n"
            f"  d_model={self.d_model},\n"
            f"  encoder_layers={len(self.encoder.layers)},\n"
            f"  decoder_layers={len(self.decoder.layers)},\n"
            f"  parameters={self.count_parameters():,}\n"
            f")"
        )


class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing Loss
    
    在机器翻译中常用，可以防止模型过于自信
    """
    
    def __init__(self, vocab_size: int, smoothing: float = 0.1, pad_idx: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.smoothing = smoothing
        self.pad_idx = pad_idx
        self.confidence = 1.0 - smoothing
    
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [batch, seq_len, vocab_size]
            target: [batch, seq_len]
        
        Returns:
            loss: scalar
        """
        logits = logits.contiguous().view(-1, self.vocab_size)
        target = target.contiguous().view(-1)
        
        # 创建smoothed labels
        smooth_labels = torch.full_like(logits, self.smoothing / (self.vocab_size - 2))
        smooth_labels.scatter_(1, target.unsqueeze(1), self.confidence)
        smooth_labels[:, self.pad_idx] = 0
        
        # 忽略padding位置
        mask = (target != self.pad_idx).float().unsqueeze(1)
        smooth_labels = smooth_labels * mask
        
        # KL散度
        log_probs = F.log_softmax(logits, dim=-1)
        loss = -torch.sum(smooth_labels * log_probs) / mask.sum()
        
        return loss


if __name__ == "__main__":
    # 测试模型
    print("Testing Transformer model...")
    
    # 模型配置
    model = Transformer(
        src_vocab_size=10000,
        tgt_vocab_size=10000,
        d_model=512,
        num_heads=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        d_ff=2048,
        max_seq_len=512,
        dropout=0.1,
        use_triton=True
    )
    
    print(model)
    
    # 测试前向传播
    if torch.cuda.is_available():
        model = model.cuda()
        src = torch.randint(1, 10000, (2, 20)).cuda()
        tgt = torch.randint(1, 10000, (2, 15)).cuda()
        
        logits = model(src, tgt)
        print(f"Input shapes: src={src.shape}, tgt={tgt.shape}")
        print(f"Output shape: {logits.shape}")
        
        # 测试生成
        generated = model.generate(src, max_length=30, bos_idx=1, eos_idx=2)
        print(f"Generated shape: {generated.shape}")
        
        print("✓ All tests passed!")
    else:
        print("CUDA not available, skipping GPU tests")

