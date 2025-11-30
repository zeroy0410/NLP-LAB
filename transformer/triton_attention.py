"""
Triton实现的Flash Attention算子
基于 "FlashAttention: Fast and Memory-Efficient Exact Attention" 论文
针对RTX 4090 (Ada Lovelace, SM89) 优化

共享内存限制: ~99KB (101376 bytes)
"""

import torch
import triton
import triton.language as tl
import math


@triton.jit
def _flash_attention_forward_kernel(
    Q, K, V, Out,
    Lse,  # log-sum-exp for backward
    sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qk,
    stride_kb, stride_kh, stride_kn, stride_kk,
    stride_vb, stride_vh, stride_vn, stride_vk,
    stride_ob, stride_oh, stride_om, stride_ok,
    stride_lseb, stride_lseh, stride_lsem,
    seq_len_q, seq_len_k,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    """
    Flash Attention前向传播kernel
    """
    # 获取当前block的位置
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    
    # 基础偏移量计算
    q_offset = off_hz * stride_qh
    k_offset = off_hz * stride_kh
    v_offset = off_hz * stride_vh
    o_offset = off_hz * stride_oh
    lse_offset = off_hz * stride_lseh
    
    # 初始化指针偏移
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    
    # Q指针: [BLOCK_M, BLOCK_K]
    q_ptrs = Q + q_offset + (offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk)
    # K指针: [BLOCK_N, BLOCK_K]
    k_ptrs = K + k_offset + (offs_n[:, None] * stride_kn + offs_k[None, :] * stride_kk)
    # V指针: [BLOCK_N, BLOCK_K]
    v_ptrs = V + v_offset + (offs_n[:, None] * stride_vn + offs_k[None, :] * stride_vk)
    
    # 初始化累加器
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1e-6  # 避免除零
    acc = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)
    
    # 加载Q块
    q_mask = offs_m[:, None] < seq_len_q
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)
    
    # 确定K/V的迭代范围
    if IS_CAUSAL:
        # Causal: 只需要计算到当前query位置
        end_n = tl.minimum((start_m + 1) * BLOCK_M, seq_len_k)
    else:
        end_n = seq_len_k
    
    # 遍历K/V的所有块
    for start_n in range(0, end_n, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        
        # 当前K/V块的有效范围
        curr_n = start_n + offs_n
        
        # 加载K块
        k_mask = curr_n[:, None] < seq_len_k
        k = tl.load(k_ptrs + start_n * stride_kn, mask=k_mask, other=0.0)
        
        # QK^T: [BLOCK_M, BLOCK_N]
        qk = tl.dot(q, tl.trans(k))
        qk = qk * sm_scale
        
        # 边界mask - 对超出范围的位置设为-inf
        valid_mask = (offs_m[:, None] < seq_len_q) & (curr_n[None, :] < seq_len_k)
        
        # Causal mask
        if IS_CAUSAL:
            causal_mask = offs_m[:, None] >= curr_n[None, :]
            valid_mask = valid_mask & causal_mask
        
        qk = tl.where(valid_mask, qk, float("-inf"))
        
        # Online softmax
        m_ij = tl.max(qk, axis=1)
        m_ij = tl.where(m_ij == float("-inf"), m_i, m_ij)  # 处理全-inf的行
        m_new = tl.maximum(m_i, m_ij)
        
        # 数值稳定的指数计算
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        p = tl.where(valid_mask, p, 0.0)  # 确保无效位置为0
        
        # 更新l_i
        l_new = alpha * l_i + tl.sum(p, axis=1)
        
        # 加载V块
        v_mask = curr_n[:, None] < seq_len_k
        v = tl.load(v_ptrs + start_n * stride_vn, mask=v_mask, other=0.0)
        
        # 更新累加器: acc = alpha * acc + p @ v
        acc = acc * alpha[:, None]
        acc = acc + tl.dot(p.to(v.dtype), v)
        
        # 更新状态
        m_i = m_new
        l_i = l_new
    
    # 处理l_i为0的情况（避免除零）
    l_i = tl.where(l_i > 0, l_i, 1.0)
    
    # 最终归一化
    acc = acc / l_i[:, None]
    
    # 存储输出
    o_ptrs = Out + o_offset + (offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok)
    o_mask = offs_m[:, None] < seq_len_q
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=o_mask)
    
    # 存储log-sum-exp
    lse_ptrs = Lse + lse_offset + offs_m * stride_lsem
    lse_mask = offs_m < seq_len_q
    lse = m_i + tl.log(l_i)
    tl.store(lse_ptrs, lse, mask=lse_mask)


@triton.jit
def _flash_attention_backward_kernel(
    Q, K, V, Out,
    dOut, dQ, dK, dV,
    Lse,
    sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qk,
    stride_kb, stride_kh, stride_kn, stride_kk,
    stride_vb, stride_vh, stride_vn, stride_vk,
    stride_ob, stride_oh, stride_om, stride_ok,
    stride_lseb, stride_lseh, stride_lsem,
    seq_len_q, seq_len_k,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    """
    Flash Attention反向传播kernel
    """
    start_n = tl.program_id(0)
    off_hz = tl.program_id(1)
    
    k_offset = off_hz * stride_kh
    v_offset = off_hz * stride_vh
    q_offset = off_hz * stride_qh
    o_offset = off_hz * stride_oh
    lse_offset = off_hz * stride_lseh
    
    offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    
    # 加载K, V块
    k_ptrs = K + k_offset + (offs_n[:, None] * stride_kn + offs_k[None, :] * stride_kk)
    v_ptrs = V + v_offset + (offs_n[:, None] * stride_vn + offs_k[None, :] * stride_vk)
    
    k_mask = offs_n[:, None] < seq_len_k
    k = tl.load(k_ptrs, mask=k_mask, other=0.0)
    v = tl.load(v_ptrs, mask=k_mask, other=0.0)
    
    # 初始化dK, dV累加器
    dk = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
    
    # 确定遍历Q的起始位置
    if IS_CAUSAL:
        start_m_idx = start_n * BLOCK_N // BLOCK_M
    else:
        start_m_idx = 0
    
    num_m_blocks = tl.cdiv(seq_len_q, BLOCK_M)
    
    for block_m_idx in range(start_m_idx, num_m_blocks):
        offs_m_curr = block_m_idx * BLOCK_M + offs_m
        
        # 加载Q, O, dO, LSE
        q_ptrs_curr = Q + q_offset + (offs_m_curr[:, None] * stride_qm + offs_k[None, :] * stride_qk)
        o_ptrs_curr = Out + o_offset + (offs_m_curr[:, None] * stride_om + offs_k[None, :] * stride_ok)
        do_ptrs_curr = dOut + o_offset + (offs_m_curr[:, None] * stride_om + offs_k[None, :] * stride_ok)
        lse_ptrs_curr = Lse + lse_offset + offs_m_curr * stride_lsem
        
        q_mask_curr = offs_m_curr[:, None] < seq_len_q
        q_curr = tl.load(q_ptrs_curr, mask=q_mask_curr, other=0.0)
        o_curr = tl.load(o_ptrs_curr, mask=q_mask_curr, other=0.0)
        do_curr = tl.load(do_ptrs_curr, mask=q_mask_curr, other=0.0)
        
        lse_mask_curr = offs_m_curr < seq_len_q
        lse_curr = tl.load(lse_ptrs_curr, mask=lse_mask_curr, other=0.0)
        
        # 重新计算attention scores
        qk = tl.dot(q_curr, tl.trans(k))
        qk = qk * sm_scale
        
        # Mask
        valid_mask = (offs_m_curr[:, None] < seq_len_q) & (offs_n[None, :] < seq_len_k)
        if IS_CAUSAL:
            causal_mask = offs_m_curr[:, None] >= offs_n[None, :]
            valid_mask = valid_mask & causal_mask
        
        # P = softmax(QK^T)
        p = tl.exp(qk - lse_curr[:, None])
        p = tl.where(valid_mask, p, 0.0)
        
        # dV = P^T @ dO
        dv = dv + tl.dot(tl.trans(p.to(do_curr.dtype)), do_curr)
        
        # dP = dO @ V^T
        dp = tl.dot(do_curr, tl.trans(v))
        
        # D = rowsum(dO * O)
        D = tl.sum(do_curr * o_curr, axis=1)
        
        # dS = P * (dP - D)
        ds = p * (dp - D[:, None])
        ds = ds * sm_scale
        
        # dK = dS^T @ Q
        dk = dk + tl.dot(tl.trans(ds.to(q_curr.dtype)), q_curr)
        
        # dQ
        dq_curr = tl.dot(ds.to(k.dtype), k)
        dq_ptrs_curr = dQ + q_offset + (offs_m_curr[:, None] * stride_qm + offs_k[None, :] * stride_qk)
        tl.atomic_add(dq_ptrs_curr, dq_curr, mask=q_mask_curr)
    
    # 存储dK, dV
    dk_ptrs = dK + k_offset + (offs_n[:, None] * stride_kn + offs_k[None, :] * stride_kk)
    dv_ptrs = dV + v_offset + (offs_n[:, None] * stride_vn + offs_k[None, :] * stride_vk)
    
    dk_mask = offs_n[:, None] < seq_len_k
    tl.store(dk_ptrs, dk.to(dK.dtype.element_ty), mask=dk_mask)
    tl.store(dv_ptrs, dv.to(dV.dtype.element_ty), mask=dk_mask)


def _get_block_sizes(head_dim: int):
    """
    根据head_dim选择合适的block size
    确保共享内存不超过RTX 4090的限制 (~99KB)
    
    共享内存估算 (float32):
    - Q: BLOCK_M * head_dim * 4
    - K: BLOCK_N * head_dim * 4  
    - V: BLOCK_N * head_dim * 4
    - qk: BLOCK_M * BLOCK_N * 4
    - acc: BLOCK_M * head_dim * 4
    
    总计约: (2*BLOCK_M + 2*BLOCK_N) * head_dim * 4 + BLOCK_M * BLOCK_N * 4
    """
    if head_dim <= 32:
        return 64, 64  # ~26KB shared memory
    elif head_dim <= 64:
        return 64, 32  # ~50KB shared memory
    elif head_dim <= 96:
        return 32, 32  # ~50KB shared memory
    elif head_dim <= 128:
        # head_dim=128时需要更小的block避免超过99KB限制
        # 计算: (2*16 + 2*16) * 128 * 4 + 16*16*4 = 33KB
        return 16, 16
    else:
        return 16, 16


class TritonFlashAttention(torch.autograd.Function):
    """
    Flash Attention的PyTorch接口
    支持自动求导
    """
    
    @staticmethod
    def forward(ctx, q, k, v, causal=False):
        """
        前向传播
        
        Args:
            q: Query tensor [batch, heads, seq_len_q, head_dim]
            k: Key tensor [batch, heads, seq_len_k, head_dim]
            v: Value tensor [batch, heads, seq_len_k, head_dim]
            causal: 是否使用causal mask
        
        Returns:
            output: [batch, heads, seq_len_q, head_dim]
        """
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        
        batch, heads, seq_len_q, head_dim = q.shape
        _, _, seq_len_k, _ = k.shape
        
        out = torch.empty_like(q)
        lse = torch.empty((batch, heads, seq_len_q), device=q.device, dtype=torch.float32)
        
        sm_scale = 1.0 / math.sqrt(head_dim)
        
        # 选择合适的block size
        BLOCK_M, BLOCK_N = _get_block_sizes(head_dim)
        BLOCK_K = head_dim
        
        grid = (triton.cdiv(seq_len_q, BLOCK_M), batch * heads)
        
        _flash_attention_forward_kernel[grid](
            q, k, v, out,
            lse,
            sm_scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            seq_len_q, seq_len_k,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            IS_CAUSAL=causal,
            num_stages=2,
            num_warps=4,
        )
        
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.sm_scale = sm_scale
        ctx.causal = causal
        ctx.BLOCK_M = BLOCK_M
        ctx.BLOCK_N = BLOCK_N
        ctx.BLOCK_K = BLOCK_K
        
        return out
    
    @staticmethod
    def backward(ctx, dout):
        """反向传播"""
        q, k, v, out, lse = ctx.saved_tensors
        
        dout = dout.contiguous()
        dq = torch.zeros_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        
        batch, heads, seq_len_q, head_dim = q.shape
        _, _, seq_len_k, _ = k.shape
        
        grid = (triton.cdiv(seq_len_k, ctx.BLOCK_N), batch * heads)
        
        _flash_attention_backward_kernel[grid](
            q, k, v, out,
            dout, dq, dk, dv,
            lse,
            ctx.sm_scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            seq_len_q, seq_len_k,
            BLOCK_M=ctx.BLOCK_M,
            BLOCK_N=ctx.BLOCK_N,
            BLOCK_K=ctx.BLOCK_K,
            IS_CAUSAL=ctx.causal,
            num_stages=2,
            num_warps=4,
        )
        
        return dq, dk, dv, None


def triton_flash_attention(q, k, v, causal=False):
    """
    Triton Flash Attention的便捷接口
    
    Args:
        q: Query tensor [batch, heads, seq_len_q, head_dim]
        k: Key tensor [batch, heads, seq_len_k, head_dim]
        v: Value tensor [batch, heads, seq_len_k, head_dim]
        causal: 是否使用causal mask
    
    Returns:
        output: [batch, heads, seq_len_q, head_dim]
    """
    return TritonFlashAttention.apply(q, k, v, causal)


# ============== 标准Attention实现 (用于对比和fallback) ==============

def standard_attention(q, k, v, mask=None, causal=False):
    """
    标准的scaled dot-product attention实现
    """
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)
    
    attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    
    if causal:
        seq_len_q, seq_len_k = q.shape[2], k.shape[2]
        causal_mask = torch.triu(
            torch.ones(seq_len_q, seq_len_k, device=q.device, dtype=torch.bool),
            diagonal=1
        )
        attn_scores = attn_scores.masked_fill(causal_mask, float('-inf'))
    
    if mask is not None:
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
    
    attn_weights = torch.softmax(attn_scores, dim=-1)
    attn_weights = torch.nan_to_num(attn_weights, nan=0.0)  # 处理全-inf行
    
    output = torch.matmul(attn_weights, v)
    return output


def scaled_dot_product_attention(q, k, v, mask=None, causal=False, use_triton=True):
    """
    统一的attention接口
    """
    if use_triton and q.is_cuda and mask is None:
        try:
            return triton_flash_attention(q, k, v, causal)
        except Exception as e:
            print(f"Triton attention failed, falling back to standard: {e}")
    
    return standard_attention(q, k, v, mask, causal)


if __name__ == "__main__":
    print("Testing Triton Flash Attention...")
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Capability: {torch.cuda.get_device_capability(0)}")
    print()
    
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Using dtype: {dtype}")
    
    # 测试配置
    test_cases = [
        (2, 4, 64, 32),
        (4, 8, 128, 64),
        (2, 8, 256, 64),
        (1, 16, 512, 64),
        (4, 8, 128, 128),
    ]
    
    all_passed = True
    
    for batch, heads, seq_len, head_dim in test_cases:
        print(f"\nTest: batch={batch}, heads={heads}, seq_len={seq_len}, head_dim={head_dim}")
        BLOCK_M, BLOCK_N = _get_block_sizes(head_dim)
        print(f"  Block sizes: BLOCK_M={BLOCK_M}, BLOCK_N={BLOCK_N}")
        
        q = torch.randn(batch, heads, seq_len, head_dim, device='cuda', dtype=dtype)
        k = torch.randn(batch, heads, seq_len, head_dim, device='cuda', dtype=dtype)
        v = torch.randn(batch, heads, seq_len, head_dim, device='cuda', dtype=dtype)
        
        # Non-causal
        try:
            out_triton = triton_flash_attention(q, k, v, causal=False)
            out_standard = standard_attention(q.float(), k.float(), v.float(), causal=False).to(dtype)
            diff = (out_triton - out_standard).abs().max().item()
            status = "✓" if diff < 0.02 else "✗"
            print(f"  {status} Non-causal: max_diff={diff:.6f}")
            if diff >= 0.02:
                all_passed = False
        except Exception as e:
            print(f"  ✗ Non-causal failed: {e}")
            all_passed = False
        
        # Causal
        try:
            out_triton_c = triton_flash_attention(q, k, v, causal=True)
            out_standard_c = standard_attention(q.float(), k.float(), v.float(), causal=True).to(dtype)
            diff_c = (out_triton_c - out_standard_c).abs().max().item()
            status = "✓" if diff_c < 0.02 else "✗"
            print(f"  {status} Causal: max_diff={diff_c:.6f}")
            if diff_c >= 0.02:
                all_passed = False
        except Exception as e:
            print(f"  ✗ Causal failed: {e}")
            all_passed = False
    
    print("\n" + "="*50)
    if all_passed:
        print("All tests passed! ✓")
    else:
        print("Some tests failed! ✗")
