from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.utils import set_weight_attrs


@register_quantization_config("svd")
class SVDConfig(QuantizationConfig):
    """vLLM quantization-style config for SVD low-rank linear layers."""

    def __init__(
        self,
        rank: int | None = None,
        rank_map: dict[str, int] | None = None,
        modules_to_not_convert: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.rank_map = rank_map or {}
        self.modules_to_not_convert = modules_to_not_convert or []

        if self.rank is None and not self.rank_map:
            raise ValueError("SVDConfig requires rank or rank_map to be set.")

    @classmethod
    def get_name(cls) -> str:
        return "svd"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["svd_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SVDConfig":
        rank = cls.get_from_keys_or(config, ["rank"], None)
        rank_map = cls.get_from_keys_or(config, ["rank_map"], None)
        modules_to_not_convert = cls.get_from_keys_or(
            config, ["modules_to_not_convert"], None
        )
        return cls(rank, rank_map, modules_to_not_convert)

    def _resolve_rank(self, prefix: str) -> int:
        if prefix in self.rank_map:
            return self.rank_map[prefix]

        suffix_matches = [
            value for key, value in self.rank_map.items() if prefix.endswith(key)
        ]
        if len(suffix_matches) > 1:
            raise ValueError(
                f"Ambiguous rank_map entries for prefix '{prefix}': {self.rank_map}"
            )
        if suffix_matches:
            return suffix_matches[0]

        if self.rank is None:
            raise ValueError(f"No SVD rank configured for prefix '{prefix}'.")
        return self.rank

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> LinearMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        if is_layer_skipped(
            prefix,
            self.modules_to_not_convert,
            self.packed_modules_mapping,
            skip_with_substr=True,
        ):
            return UnquantizedLinearMethod()
        return SVDLinearMethod(self._resolve_rank(prefix))

    def apply_vllm_mapper(self, hf_to_vllm_mapper):
        if self.modules_to_not_convert:
            self.modules_to_not_convert = hf_to_vllm_mapper.apply_list(
                self.modules_to_not_convert
            )


class SVDLinearMethod(LinearMethodBase):
    """Two-GEMM SVD linear method using vLLM's native GEMM dispatch."""

    def __init__(self, rank: int) -> None:
        if rank <= 0:
            raise ValueError(f"SVD rank must be > 0, got {rank}.")
        self.rank = rank

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        extra_weight_attrs.pop("weight_loader")
        output_size_per_partition = sum(output_partition_sizes)
        if self.rank > max(input_size, output_size):
            raise ValueError(
                f"SVD rank {self.rank} exceeds max(input_size={input_size}, "
                f"output_size={output_size})."
            )

        svd_v = Parameter(
            torch.empty(
                self.rank,
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(svd_v, {"input_dim": 1} | extra_weight_attrs)
        layer.register_parameter("svd_v", svd_v)

        svd_u_attrs = dict(extra_weight_attrs)
        if output_size_per_partition != output_size:
            svd_u_attrs["output_dim"] = 0
        svd_u = Parameter(
            torch.empty(
                output_size_per_partition,
                self.rank,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("svd_u", svd_u)
        set_weight_attrs(svd_u, svd_u_attrs)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = F.linear(x, layer.svd_v)
        return F.linear(hidden, layer.svd_u, bias)
