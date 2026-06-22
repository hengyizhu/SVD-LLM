from collections.abc import Iterable
import os

import torch
from torch import nn
import triton
import triton.language as tl
from transformers import LlamaConfig

from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention, EncoderOnlyAttention
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType

from vllm.model_executor.models.interfaces import SupportsLoRA, SupportsPP
from vllm.model_executor.models.llama import LlamaForCausalLM, LlamaModel
from vllm.model_executor.models.utils import AutoWeightsLoader, PPMissingLayer
from vllm.model_executor.models.utils import extract_layer_index, is_pp_missing_parameter
from vllm.utils.torch_utils import direct_register_custom_op


def _get_svd_ratio(config: LlamaConfig) -> float:
    ratio = getattr(config, "svdllm_ratio", None)
    if ratio is None:
        raise ValueError(
            "SVDLlamaForCausalLM requires config.svdllm_ratio. "
            "Export the SVD-LLM v1 checkpoint with "
            "experiments/export_v1_svd_for_vllm.py."
        )
    return float(ratio)


def _densify_single_projections(config: LlamaConfig) -> bool:
    return bool(getattr(config, "svdllm_dense_single_projections", False))


def _get_attn_rank(config: LlamaConfig, hidden_size: int) -> int:
    rank = getattr(config, "svdllm_attn_rank", None)
    if rank is not None:
        return int(rank)
    return int(hidden_size * _get_svd_ratio(config) / 2)


def _get_mlp_rank(
    config: LlamaConfig,
    hidden_size: int,
    intermediate_size: int,
) -> int:
    rank = getattr(config, "svdllm_mlp_rank", None)
    if rank is not None:
        return int(rank)
    ratio = _get_svd_ratio(config)
    return int(intermediate_size * hidden_size * ratio / (intermediate_size + hidden_size))


def _linear(
    layer: ReplicatedLinear | MergedColumnParallelLinear,
    x: torch.Tensor,
) -> torch.Tensor:
    out, _ = layer(x)
    return out


def _map_packed_v_weight(name: str) -> tuple[str, int] | None:
    attn_v_shards = {
        ".q_v_proj.weight": (".qkv_v_proj.weight", 0),
        ".k_v_proj.weight": (".qkv_v_proj.weight", 1),
        ".v_v_proj.weight": (".qkv_v_proj.weight", 2),
    }
    mlp_v_shards = {
        ".gate_v_proj.weight": (".gate_up_v_proj.weight", 0),
        ".up_v_proj.weight": (".gate_up_v_proj.weight", 1),
    }
    for suffix, replacement in (attn_v_shards | mlp_v_shards).items():
        if name.endswith(suffix):
            target_suffix, shard_id = replacement
            return name.removesuffix(suffix) + target_suffix, shard_id
    return None


def _u_fusion_mode() -> str:
    return os.environ.get("SVDLLM_VLLM_FUSE_U", "0").lower()


def _pack_v_enabled() -> bool:
    return os.environ.get("SVDLLM_VLLM_PACK_V", "1").lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _use_blockdiag_u() -> bool:
    return _u_fusion_mode() in {"1", "true", "yes", "blockdiag"}


def _use_bmm_u() -> bool:
    return _u_fusion_mode() == "bmm"


def _use_triton_u() -> bool:
    return _u_fusion_mode() == "triton"


def _map_blockdiag_u_weight(name: str) -> tuple[str, int] | None:
    attn_u_shards = {
        ".q_u_proj.weight": (".qkv_u_proj.weight", 0),
        ".k_u_proj.weight": (".qkv_u_proj.weight", 1),
        ".v_u_proj.weight": (".qkv_u_proj.weight", 2),
    }
    mlp_u_shards = {
        ".gate_u_proj.weight": (".gate_up_u_proj.weight", 0),
        ".up_u_proj.weight": (".gate_up_u_proj.weight", 1),
    }
    for suffix, replacement in (attn_u_shards | mlp_u_shards).items():
        if name.endswith(suffix):
            target_suffix, shard_id = replacement
            return name.removesuffix(suffix) + target_suffix, shard_id
    return None


def _map_bmm_u_weight(name: str) -> tuple[str, int] | None:
    attn_u_shards = {
        ".q_u_proj.weight": (".qkv_u_weight", 0),
        ".k_u_proj.weight": (".qkv_u_weight", 1),
        ".v_u_proj.weight": (".qkv_u_weight", 2),
    }
    mlp_u_shards = {
        ".gate_u_proj.weight": (".gate_up_u_weight", 0),
        ".up_u_proj.weight": (".gate_up_u_weight", 1),
    }
    for suffix, replacement in (attn_u_shards | mlp_u_shards).items():
        if name.endswith(suffix):
            target_suffix, shard_id = replacement
            return name.removesuffix(suffix) + target_suffix, shard_id
    return None


def _map_grouped_u_weight(name: str) -> tuple[str, int] | None:
    attn_u_shards = {
        ".q_u_proj.weight": (".qkv_u_weight", 0),
        ".k_u_proj.weight": (".qkv_u_weight", 1),
        ".v_u_proj.weight": (".qkv_u_weight", 2),
    }
    mlp_u_shards = {
        ".gate_u_proj.weight": (".gate_up_u_weight", 0),
        ".up_u_proj.weight": (".gate_up_u_weight", 1),
    }
    for suffix, replacement in (attn_u_shards | mlp_u_shards).items():
        if name.endswith(suffix):
            target_suffix, shard_id = replacement
            return name.removesuffix(suffix) + target_suffix, shard_id
    return None


def _load_bmm_u_shard(
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    shard_id: int,
) -> None:
    param.data[shard_id].copy_(loaded_weight)


def _load_grouped_u_shard(
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    shard_id: int,
) -> None:
    param.data[shard_id].copy_(loaded_weight.t().contiguous())


@triton.jit
def _grouped_u_matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m: tl.constexpr,
    rank: tl.constexpr,
    out_size: tl.constexpr,
    groups: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_g = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k_start in range(0, rank, BLOCK_K):
        k = k_start + offs_k
        a = tl.load(
            a_ptr + offs_m[:, None] * (groups * rank) + pid_g * rank + k[None, :],
            mask=(offs_m[:, None] < m) & (k[None, :] < rank),
            other=0.0,
        )
        b = tl.load(
            b_ptr + pid_g * rank * out_size + k[:, None] * out_size + offs_n[None, :],
            mask=(k[:, None] < rank) & (offs_n[None, :] < out_size),
            other=0.0,
        )
        acc += tl.dot(a, b)

    tl.store(
        c_ptr + offs_m[:, None] * (groups * out_size) + pid_g * out_size + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < m) & (offs_n[None, :] < out_size),
    )


def _grouped_u_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    groups: int,
    rank: int,
    out_size: int,
) -> torch.Tensor:
    x_flat = x.reshape(-1, groups * rank)
    out = torch.empty(
        (x_flat.shape[0], groups * out_size),
        device=x.device,
        dtype=x.dtype,
    )
    grid = (
        triton.cdiv(out_size, 64),
        triton.cdiv(x_flat.shape[0], 16),
        groups,
    )
    _grouped_u_matmul_kernel[grid](
        x_flat,
        weight,
        out,
        x_flat.shape[0],
        rank,
        out_size,
        groups,
        BLOCK_M=16,
        BLOCK_N=64,
        BLOCK_K=64,
    )
    return out.reshape(*x.shape[:-1], groups * out_size)


def _grouped_u_matmul_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    groups: int,
    rank: int,
    out_size: int,
) -> torch.Tensor:
    return torch.empty(
        (*x.shape[:-1], groups * out_size),
        device=x.device,
        dtype=x.dtype,
    )


try:
    direct_register_custom_op(
        op_name="svdllm_grouped_u_matmul",
        op_func=_grouped_u_matmul,
        mutates_args=[],
        fake_impl=_grouped_u_matmul_fake,
    )
    svdllm_grouped_u_matmul = torch.ops.vllm.svdllm_grouped_u_matmul
except AttributeError:
    svdllm_grouped_u_matmul = _grouped_u_matmul


def _load_blockdiag_shard(
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    shard_id: int,
    in_block: int,
    out_offset: int,
) -> None:
    if not getattr(param, "_svdllm_blockdiag_zeroed", False):
        param.data.zero_()
        setattr(param, "_svdllm_blockdiag_zeroed", True)
    out_start = out_offset
    out_end = out_start + loaded_weight.shape[0]
    in_start = shard_id * in_block
    in_end = in_start + loaded_weight.shape[1]
    param.data[out_start:out_end, in_start:in_end].copy_(loaded_weight)


def _blockdiag_out_offset(
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    shard_id: int,
) -> int:
    if param.shape[0] == 2 * loaded_weight.shape[0]:
        return shard_id * loaded_weight.shape[0]
    if shard_id == 0:
        return 0
    if shard_id == 1:
        return param.shape[0] - 2 * loaded_weight.shape[0]
    return param.shape[0] - loaded_weight.shape[0]


class SVDLlamaMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        config: LlamaConfig,
        quant_config: QuantizationConfig | None = None,
        bias: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported."
            )
        rank = _get_mlp_rank(config, hidden_size, intermediate_size)
        rank = max(1, min(rank, hidden_size, intermediate_size))
        self.rank = rank
        self.u_fusion = _u_fusion_mode()
        self.fuse_u = _use_blockdiag_u()
        self.bmm_u = _use_bmm_u()
        self.triton_u = _use_triton_u()
        self.pack_v = _pack_v_enabled()
        self.dense_single_projections = _densify_single_projections(config)

        if self.pack_v:
            self.gate_up_v_proj = MergedColumnParallelLinear(
                hidden_size,
                [rank, rank],
                bias=False,
                gather_output=False,
                quant_config=quant_config,
                prefix=f"{prefix}.gate_up_v_proj",
                disable_tp=True,
            )
        else:
            self.gate_v_proj = ReplicatedLinear(
                hidden_size,
                rank,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.gate_v_proj",
            )
            self.up_v_proj = ReplicatedLinear(
                hidden_size,
                rank,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.up_v_proj",
            )
        if self.triton_u:
            self.gate_up_u_weight = nn.Parameter(
                torch.empty(2, rank, intermediate_size),
                requires_grad=False,
            )
            self.act_fn = SiluAndMul()
        elif self.bmm_u:
            self.gate_up_u_weight = nn.Parameter(
                torch.empty(2, intermediate_size, rank),
                requires_grad=False,
            )
            self.act_fn = SiluAndMul()
        elif self.fuse_u:
            self.gate_up_u_proj = ReplicatedLinear(
                2 * rank,
                2 * intermediate_size,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.gate_up_u_proj",
            )
            self.act_fn = SiluAndMul()
        else:
            self.gate_u_proj = ReplicatedLinear(
                rank,
                intermediate_size,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.gate_u_proj",
            )
            self.up_u_proj = ReplicatedLinear(
                rank,
                intermediate_size,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.up_u_proj",
            )
        if self.dense_single_projections:
            self.down_proj = ReplicatedLinear(
                intermediate_size,
                hidden_size,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.down_proj",
            )
        else:
            self.down_v_proj = ReplicatedLinear(
                intermediate_size,
                rank,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.down_v_proj",
            )
            self.down_u_proj = ReplicatedLinear(
                rank,
                hidden_size,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.down_u_proj",
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pack_v:
            gate_up_v = _linear(self.gate_up_v_proj, x)
        else:
            gate_up_v = torch.cat(
                [_linear(self.gate_v_proj, x), _linear(self.up_v_proj, x)],
                dim=-1,
            )
        if self.triton_u:
            gate_up = svdllm_grouped_u_matmul(
                gate_up_v,
                self.gate_up_u_weight,
                groups=2,
                rank=self.rank,
                out_size=self.gate_up_u_weight.shape[2],
            )
            hidden = self.act_fn(gate_up)
        elif self.bmm_u:
            leading_shape = gate_up_v.shape[:-1]
            gate_up_h = gate_up_v.reshape(-1, 2, self.rank).transpose(0, 1)
            gate_up = torch.bmm(
                gate_up_h,
                self.gate_up_u_weight.transpose(1, 2),
            )
            gate_up = gate_up.transpose(0, 1).reshape(
                *leading_shape,
                2 * self.gate_up_u_weight.shape[1],
            )
            hidden = self.act_fn(gate_up)
        elif self.fuse_u:
            gate_up = _linear(self.gate_up_u_proj, gate_up_v)
            hidden = self.act_fn(gate_up)
        else:
            gate_v, up_v = gate_up_v.split(self.rank, dim=-1)
            gate = _linear(self.gate_u_proj, gate_v)
            up = _linear(self.up_u_proj, up_v)
            hidden = torch.nn.functional.silu(gate) * up
        if self.dense_single_projections:
            return _linear(self.down_proj, hidden)
        return _linear(self.down_u_proj, _linear(self.down_v_proj, hidden))


class SVDLlamaAttention(nn.Module):
    def __init__(
        self,
        config: LlamaConfig,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position_embeddings: int = 8192,
        quant_config: QuantizationConfig | None = None,
        bias: bool = False,
        bias_o_proj: bool = False,
        cache_config: CacheConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
    ) -> None:
        super().__init__()
        layer_idx = extract_layer_index(prefix)
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)

        head_dim = getattr(config, "head_dim", None)
        self.head_dim = head_dim or self.hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.max_position_embeddings = max_position_embeddings

        rank = _get_attn_rank(config, hidden_size)
        rank = max(1, min(rank, hidden_size))
        self.rank = rank
        self.u_fusion = _u_fusion_mode()
        self.fuse_u = _use_blockdiag_u()
        self.bmm_u = _use_bmm_u()
        self.triton_u = _use_triton_u()
        self.pack_v = _pack_v_enabled()
        self.dense_single_projections = _densify_single_projections(config)

        if self.pack_v:
            self.qkv_v_proj = MergedColumnParallelLinear(
                hidden_size,
                [rank, rank, rank],
                bias=False,
                gather_output=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_v_proj",
                disable_tp=True,
            )
        else:
            self.q_v_proj = ReplicatedLinear(
                hidden_size,
                rank,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_v_proj",
            )
            self.k_v_proj = ReplicatedLinear(
                hidden_size,
                rank,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.k_v_proj",
            )
            self.v_v_proj = ReplicatedLinear(
                hidden_size,
                rank,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.v_v_proj",
            )
        if self.triton_u:
            if self.q_size != self.kv_size:
                raise ValueError(
                    "SVDLLM_VLLM_FUSE_U=triton currently requires q_size == kv_size. "
                    f"Got q_size={self.q_size}, kv_size={self.kv_size}."
                )
            self.qkv_u_weight = nn.Parameter(
                torch.empty(3, rank, self.q_size),
                requires_grad=False,
            )
        elif self.bmm_u:
            if self.q_size != self.kv_size:
                raise ValueError(
                    "SVDLLM_VLLM_FUSE_U=bmm currently requires q_size == kv_size. "
                    f"Got q_size={self.q_size}, kv_size={self.kv_size}."
                )
            self.qkv_u_weight = nn.Parameter(
                torch.empty(3, self.q_size, rank),
                requires_grad=False,
            )
        elif self.fuse_u:
            self.qkv_u_proj = ReplicatedLinear(
                3 * rank,
                self.q_size + 2 * self.kv_size,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_u_proj",
            )
        else:
            self.q_u_proj = ReplicatedLinear(
                rank,
                self.total_num_heads * self.head_dim,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.q_u_proj",
            )
            self.k_u_proj = ReplicatedLinear(
                rank,
                self.total_num_kv_heads * self.head_dim,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.k_u_proj",
            )
            self.v_u_proj = ReplicatedLinear(
                rank,
                self.total_num_kv_heads * self.head_dim,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.v_u_proj",
            )
        if self.dense_single_projections:
            self.o_proj = ReplicatedLinear(
                self.total_num_heads * self.head_dim,
                hidden_size,
                bias=bias_o_proj,
                quant_config=quant_config,
                prefix=f"{prefix}.o_proj",
            )
        else:
            self.o_v_proj = ReplicatedLinear(
                self.total_num_heads * self.head_dim,
                rank,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.o_v_proj",
            )
            self.o_u_proj = ReplicatedLinear(
                rank,
                hidden_size,
                bias=bias_o_proj,
                quant_config=quant_config,
                prefix=f"{prefix}.o_u_proj",
            )

        self._init_rotary_emb(config, quant_config=quant_config)

        sliding_window = None
        if layer_types := getattr(config, "layer_types", None):
            effective_layer_idx = layer_idx
            if hasattr(config, "target_layer_count"):
                effective_layer_idx = layer_idx - config.target_layer_count
            assert effective_layer_idx < len(layer_types)
            if layer_types[effective_layer_idx] == "sliding_attention":
                sliding_window = config.sliding_window

        attn_cls = (
            EncoderOnlyAttention
            if attn_type == AttentionType.ENCODER_ONLY
            else Attention
        )
        self.attn = attn_cls(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sliding_window,
            attn_type=attn_type,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if self.pack_v:
            qkv_v = _linear(self.qkv_v_proj, hidden_states)
        else:
            qkv_v = torch.cat(
                [
                    _linear(self.q_v_proj, hidden_states),
                    _linear(self.k_v_proj, hidden_states),
                    _linear(self.v_v_proj, hidden_states),
                ],
                dim=-1,
            )
        if self.triton_u:
            qkv = svdllm_grouped_u_matmul(
                qkv_v,
                self.qkv_u_weight,
                groups=3,
                rank=self.rank,
                out_size=self.qkv_u_weight.shape[2],
            )
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        elif self.bmm_u:
            leading_shape = qkv_v.shape[:-1]
            qkv_h = qkv_v.reshape(-1, 3, self.rank).transpose(0, 1)
            qkv = torch.bmm(qkv_h, self.qkv_u_weight.transpose(1, 2))
            qkv = qkv.transpose(0, 1).reshape(
                *leading_shape,
                self.q_size + 2 * self.kv_size,
            )
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        elif self.fuse_u:
            qkv = _linear(self.qkv_u_proj, qkv_v)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        else:
            q_v, k_v, v_v = qkv_v.split(self.rank, dim=-1)
            q = _linear(self.q_u_proj, q_v)
            k = _linear(self.k_u_proj, k_v)
            v = _linear(self.v_u_proj, v_v)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        if self.dense_single_projections:
            return _linear(self.o_proj, attn_output)
        return _linear(self.o_u_proj, _linear(self.o_v_proj, attn_output))

    def _init_rotary_emb(
        self,
        config: LlamaConfig,
        quant_config: QuantizationConfig | None,
    ) -> None:
        is_neox_style = True
        is_gguf = quant_config and quant_config.get_name() == "gguf"
        if is_gguf and config.model_type == "llama":
            is_neox_style = False

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=self.max_position_embeddings,
            rope_parameters=getattr(config, "rope_parameters", None),
            is_neox_style=is_neox_style,
        )


class SVDLlamaDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        config: LlamaConfig | None = None,
    ) -> None:
        super().__init__()
        config = config or vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = self.get_quant_config(vllm_config)

        self.hidden_size = config.hidden_size
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        attention_bias = getattr(config, "attention_bias", False) or getattr(
            config, "bias", False
        )
        bias_o_proj = attention_bias
        if hasattr(config, "qkv_bias"):
            attention_bias = config.qkv_bias

        if getattr(config, "is_causal", True):
            attn_type = AttentionType.DECODER
        else:
            attn_type = AttentionType.ENCODER_ONLY

        self.self_attn = SVDLlamaAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=getattr(
                config, "num_key_value_heads", config.num_attention_heads
            ),
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            bias=attention_bias,
            bias_o_proj=bias_o_proj,
            cache_config=cache_config,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
        )
        self.mlp = SVDLlamaMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            config=config,
            quant_config=quant_config,
            bias=getattr(config, "mlp_bias", False),
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

    def get_quant_config(self, vllm_config: VllmConfig) -> QuantizationConfig | None:
        return vllm_config.quant_config


class SVDLlamaModel(LlamaModel):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=SVDLlamaDecoderLayer,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                continue
            if is_pp_missing_parameter(name, self):
                continue
            bmm_u_mapping = _map_bmm_u_weight(name)
            if bmm_u_mapping is not None and bmm_u_mapping[0] in params_dict:
                param_name, shard_id = bmm_u_mapping
                param = params_dict[param_name]
                if tuple(param.shape[1:]) == tuple(loaded_weight.shape):
                    _load_bmm_u_shard(param, loaded_weight, shard_id)
                else:
                    _load_grouped_u_shard(param, loaded_weight, shard_id)
                loaded_params.add(param_name)
                continue
            blockdiag_u_mapping = _map_blockdiag_u_weight(name)
            if blockdiag_u_mapping is not None and blockdiag_u_mapping[0] in params_dict:
                param_name, shard_id = blockdiag_u_mapping
                param = params_dict[param_name]
                _load_blockdiag_shard(
                    param,
                    loaded_weight,
                    shard_id,
                    in_block=loaded_weight.shape[1],
                    out_offset=_blockdiag_out_offset(param, loaded_weight, shard_id),
                )
                loaded_params.add(param_name)
                continue
            packed_v_mapping = _map_packed_v_weight(name)
            if packed_v_mapping is not None and packed_v_mapping[0] in params_dict:
                param_name, shard_id = packed_v_mapping
                param = params_dict[param_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(param_name)
                continue
            if name not in params_dict:
                continue
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class SVDLlamaForCausalLM(LlamaForCausalLM, SupportsLoRA, SupportsPP):
    packed_modules_mapping = {}

    def _init_model(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = SVDLlamaDecoderLayer,
    ):
        return SVDLlamaModel(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        skip_lm_head = self.config.tie_word_embeddings

        for name, loaded_weight in weights:
            if skip_lm_head and name.startswith("lm_head."):
                continue
            if "rotary_emb.inv_freq" in name:
                continue
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                continue
            if is_pp_missing_parameter(name, self):
                continue

            bmm_u_mapping = _map_bmm_u_weight(name)
            if bmm_u_mapping is not None and bmm_u_mapping[0] in params_dict:
                param_name, shard_id = bmm_u_mapping
                param = params_dict[param_name]
                if tuple(param.shape[1:]) == tuple(loaded_weight.shape):
                    _load_bmm_u_shard(param, loaded_weight, shard_id)
                else:
                    _load_grouped_u_shard(param, loaded_weight, shard_id)
                loaded_params.add(param_name)
                continue

            blockdiag_u_mapping = _map_blockdiag_u_weight(name)
            if blockdiag_u_mapping is not None and blockdiag_u_mapping[0] in params_dict:
                param_name, shard_id = blockdiag_u_mapping
                param = params_dict[param_name]
                _load_blockdiag_shard(
                    param,
                    loaded_weight,
                    shard_id,
                    in_block=loaded_weight.shape[1],
                    out_offset=_blockdiag_out_offset(param, loaded_weight, shard_id),
                )
                loaded_params.add(param_name)
                continue

            packed_v_mapping = _map_packed_v_weight(name)
            if packed_v_mapping is not None and packed_v_mapping[0] in params_dict:
                param_name, shard_id = packed_v_mapping
                param = params_dict[param_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(param_name)
                continue

            if name not in params_dict:
                continue

            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)

        return loaded_params
