"""Resolved target feature selection; no target-family configuration objects."""

from collections.abc import Mapping
from dataclasses import dataclass

from .._validation import positive_int
from .block import AnchoredBlockSpec


@dataclass(frozen=True, kw_only=True)
class FinalHiddenFeatureSpec:
    """Target final hidden states after its final normalization."""

    hidden_size: int

    def __post_init__(self):
        positive_int("target_features.hidden_size", self.hidden_size)

    def validate_target(self, target: Mapping) -> None:
        width = target.get("hidden_size")
        positive_int("target_config.hidden_size", width)
        if self.hidden_size != width:
            raise ValueError(
                "target_features.hidden_size must match target hidden_size"
            )


@dataclass(frozen=True, kw_only=True)
class TargetFeatureSpec:
    """Decoder output taps. Inkling2 also has a terminal post-norm tap."""

    hidden_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]

    def __post_init__(self):
        positive_int("target_features.hidden_size", self.hidden_size)
        if type(self.mask_token_id) is not int or self.mask_token_id < 0:
            raise ValueError("mask_token_id must be a nonnegative integer")
        if type(self.target_layer_ids) is not tuple or not self.target_layer_ids:
            raise ValueError("target_layer_ids must be a nonempty tuple")
        if any(type(layer) is not int or layer < 0 for layer in self.target_layer_ids):
            raise ValueError("target_layer_ids must contain nonnegative integers")
        if any(
            a >= b for a, b in zip(self.target_layer_ids, self.target_layer_ids[1:])
        ):
            raise ValueError(
                "target_layer_ids must be strictly increasing, the capture order"
            )

    def resolve_inkling_layers(self, target: Mapping, *, num_passes=None):
        loop = target.get("loop_config") or {}
        depth = loop.get("num_passes") if num_passes is None else num_passes
        if (
            target.get("num_hidden_layers") != 24
            or loop.get("core_start") != 6
            or loop.get("core_end") != 18
            or type(depth) is not int
            or depth not in (3, 4, 5)
            or (depth != 3 and loop.get("is_varloop") is not True)
        ):
            raise ValueError("Invalid Inkling2 loop layout or depth")
        taps = (5, 5 + 6 * depth, 5 + 12 * depth, 12 + 12 * depth)
        if self.target_layer_ids not in ((5, 23, 41, 48), taps):
            raise ValueError(
                "Expected semantic Inkling2 taps ending at post-final-norm"
            )
        return taps

    def validate_target(self, target: Mapping) -> None:
        width = (
            target.get("hidden_size")
            if "hidden_size" in target
            else target.get("n_embd")
        )
        positive_int("target_config.hidden_size", width)
        if self.hidden_size != width:
            raise ValueError(
                "target_features.hidden_size must match target hidden_size"
            )
        count = (
            target.get("num_hidden_layers")
            if "num_hidden_layers" in target
            else target.get("n_layers")
        )
        positive_int("target_config.num_hidden_layers", count)
        if target.get("model_type") in ("inkling2_loop", "inkling2_loop_text"):
            self.resolve_inkling_layers(target)
            return
        if target.get("model_type") == "dory":
            # Taps refer to complete attention/MLP visits in the effective config.
            parts = tuple(
                target.get(f"n_{part}_layers")
                for part in ("input", "recurrent", "output")
            )
            for size in parts:
                positive_int("Dory section size", size)
            loops = target.get("n_recurrent_loops")
            positive_int("n_recurrent_loops", loops)
            if sum(parts) != count or any(size % 2 for size in parts) or loops > 4:
                raise ValueError("Invalid Dory sublayer layout")
            if (
                target.get("recurrent_kv_cache_mode", "per_loop") != "per_loop"
                or target.get("post_kv_repeats", 1) != 1
            ):
                raise ValueError("Dory taps require per_loop and one post pass")
            count = (count + (loops - 1) * parts[1]) // 2
        elif target.get("model_type") == "huginn_raven":
            prelude = target.get("n_layers_in_prelude")
            core = target.get("n_layers_in_recurrent_block")
            coda = target.get("n_layers_in_coda")
            loops = target.get("mean_recurrence")
            if (
                any(type(n) is not int or n < 0 for n in (prelude, coda))
                or type(core) is not int
                or core < 1
                or type(loops) is not int
                or loops < 1
            ):
                raise ValueError("Invalid huginn_raven recurrent block layout")
            if prelude + core + coda != count:
                raise ValueError(
                    "huginn_raven block counts must sum to num_hidden_layers"
                )
            if target.get("post_kv_repeats", 1) != 1:
                raise ValueError("huginn_raven taps require post_kv_repeats=1")
            count = prelude + loops * core + coda
        if any(layer >= count for layer in self.target_layer_ids):
            raise ValueError("target_layer_ids exceed target num_hidden_layers")
        if count - 1 in self.target_layer_ids:
            # no layer L reads it: SGLang drops the tap, HF returns the normed state
            raise ValueError("target_layer_ids cannot include the final target layer")

    def input_width(self) -> int:
        return len(self.target_layer_ids) * self.hidden_size


def validate_anchored_inputs(block, target_features) -> None:
    if type(block) is not AnchoredBlockSpec:
        raise ValueError("block must be an AnchoredBlockSpec")
    if type(target_features) is not TargetFeatureSpec:
        raise ValueError("target_features must be a TargetFeatureSpec")
