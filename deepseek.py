
from dataclasses import dataclass
from typing import Optional
import torch
from torch import nn
from .linear import ColumnParallelLinear, RowParallelLinear, Linear
from .normalization import RMSNorm
import math


@dataclass
class ModelArgs:
    '''
    A dataclass for storing the hyperparameters of the model.

    Attributes:
        d_model: int, the dimension of the model
        num_heads: int, the number of attention heads
        local_heads: int, the number of local attention heads
        q_lora_rank: int, the rank of the low-rank approximation for the query projection
        kv_lora_rank: int, the rank of the low-rank approximation for the key and value projections
        qk_nope_head_dim: int, the dimension of the query and key projections for the NOPE attention heads
        qk_rope_head_dim: int, the dimension of the query and key projections for the ROPE attention heads
        v_head_dim: int, the dimension of the value projections
        softmax_scale: float, the scaling factor for the softmax function
        max_sequence_length: int, the maximum sequence length
        original_max_sequence_length: int, the original maximum sequence length
        mscale: float, the scaling factor for the rope
        rope_factor: float, the rope factor
        max_batch_size: int, the maximum batch size
        attn_impl: str, the attention implementation ("naive" or other)
    '''
    d_model: int
    num_heads: int
    local_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    softmax_scale: float
    max_sequence_length: int
    original_max_sequence_length: int
    mscale: float
    rope_factor: float
    max_batch_size: int
    attn_impl: str = "naive"

class MLA(nn.Module):
    """Multi-Head Attention Layer
    Attribures:
        d_model: int, the dimension of the model
        num_heads: int, the number of attention heads
        local_heads: int, the number of local attention heads
        q_lora_rank: int, the rank of the low-rank approximation for the query projection
        kv_lora_rank: int, the rank of the low-rank approximation for the key and value projections
        qk_nope_head_dim: int, the dimension of the query and key projections for the NOPE attention heads
        qk_rope_head_dim: int, the dimension of the query and key projections for the ROPE attention heads
        qk_head_dim: int, the dimension of the query and key projections for the standard attention heads
        v_head_dim: int, the dimension of the value projections
        softmax_scale: float, the scaling factor for the softmax function
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.d_model = args.d_model
        self.num_heads = args.num_heads
        self.num_local_heads = args.local_heads
        self.local_heads = args.local_heads
        self.q_lora_rank = args.q_lora_rank
        self.kv_lora_rank = args.kv_lora_rank
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.qk_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim
        self.v_head_dim = args.v_head_dim
        self.softmax_scale = args.softmax_scale
        self.attn_impl = args.attn_impl

        if self.q_lora_rank == 0:
            self.wq = ColumnParallelLinear(self.d_model, self.num_heads * self.qk_head_dim)
        else: 
            self.wq_a = Linear(self.d_model, self.q_lora_rank) 
            self.q_norm = RMSNorm(self.q_lora_rank)
            self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.num_heads * self.qk_head_dim)

        self.wkv_a = Linear(self.d_model, self.kv_lora_rank + self.qk_rope_head_dim)
        self.kv_norm = RMSNorm(self.kv_lora_rank)
        self.wkv_b = ColumnParallelLinear(self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim))
        self.wo = RowParallelLinear(self.num_heads * self.v_head_dim, self.d_model)
        self.softmax_scale = self.qk_head_dim ** -0.5
        if args.max_sequence_length > args.original_max_sequence_length:
            mscale  = 0.1 * args.mscale * math.log(args.rope_factor) + 1.0
            self.softmax_scale = self.softmax_scale * mscale * mscale

        if self.attn_impl == "naive":
            self.register_buffer("k_cache", torch.zeros(args.max_batch_size, args.max_sequence_length, self.num_local_heads, self.qk_head_dim), persistent=False)
            self.register_buffer("v_cache", torch.zeros(args.max_batch_size, args.max_sequence_length, self.num_local_heads, self.v_head_dim), persistent=False)
        else:
            self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, args.max_sequence_length, self.kv_lora_rank), persistent=False)    
            self.register_buffer("pe_buffer", torch.zeros(args.max_batch_size, self.qk_rope_head_dim), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor]=None):
        '''
        Args:
            x: torch.Tensor, the input tensor of shape (batch_size, seq_length, d_model)
            start_pos: int, the starting position of the input sequence
            freqs_cis: torch.Tensor, the precomputed RoPE frequencies of shape (seq_length, qk_rope_head_dim)
            mask: Optional[torch.Tensor], the attention mask of shape (batch_size, seq_length)

        Returns:
            torch.Tensor, the output tensor of shape (batch_size, seq_length, d_model)
        '''
        batch_size, seq_length, _ = x.size()
        end_pos = start_pos + seq_length

        if self.q_lora_rank == 0:
            q = self.wq(x)
        else:
            q = self.wq_b(self.q_norm(self.wq_a(x)))

        q = q.view(batch_size, seq_length, self.num_local_heads, self.qk_head_dim)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_pe = self._apply_rotary_embeddings(q_pe, freqs_cis)
        kv = self.wkv_a(x)
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pe = self._apply_rotary_embeddings(k_pe.unsqueeze(2), freqs_cis)

        if self.attn_impl == "naive":
            q = torch.cat([q_nope, q_pe], dim=-1)
            kv = self.wkv_b(self.kv_norm(kv))
            kv = kv.view(batch_size, seq_length, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim)
            k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            k = torch.cat([k_nope, k_pe.expand(-1, -1, self.num_local_heads, -1)], dim=-1)
            self.k_cache[:batch_size, start_pos:end_pos] = k
            self.v_cache[:batch_size, start_pos:end_pos] = v
            scores = torch.einsum("bshd,blhd->bhsl", q, self.k_cache[:batch_size, :end_pos])
        else:
            wkv_b = self.wkv_b.weight if not hasattr(self.wkv_b, 'scale') or self.wkv_b.scale is None else self._weight_dequant(self.wkv_b.weight, self.wkv_b.scale, block_size=self.wkv_b.block_size)
            wkv_b = wkv_b.view(self.num_local_heads, -1, self.kv_lora_rank)
            q_nope = torch.einsum("bshd,nhd->bshn", q_nope, wkv_b[:, :self.qk_nope_head_dim])
            self.kv_cache[:batch_size, start_pos:end_pos] = self.kv_norm(kv)
            self.pe_buffer[:batch_size, :seq_length] = k_pe.squeeze(2)
            scores = (torch.einsum("bshc,btc->bsht", q_nope,self.kv_cache[:batch_size, :end_pos]) + 
                      torch.einsum("bshr,btr->bsht", q_pe, self.pe_buffer[:batch_size, :end_pos])) * self.softmax_scale
            
        if mask is not None:
            scores += mask.unsqueeze(1)
        scores = scores.softmax(dim=-1, dtype=torch.float32).to(x.dtype)
        if self.attn_impl == "naive":
            x = torch.einsum("bhst,bhtd->bshd", scores, self.v_cache[:batch_size, :end_pos])
        else:
            x = torch.einsum("bsht,btc->bshc", scores, self.kv_cache[:batch_size, : end_pos])
            x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])
        x = self.wo(x.flatten(2))
        return x

    def _apply_rotary_embeddings(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        """Apply rotary positional embeddings to the input tensor."""
        # This is a placeholder implementation - implement according to your RoPE variant
        return x

    def _weight_dequant(self, weight: torch.Tensor, scale: torch.Tensor, block_size: int = 1) -> torch.Tensor:
        """Dequantize weights if they are quantized."""
        # This is a placeholder implementation - implement according to your quantization scheme
        return weight

