"""Shared target table resolution for draft bindings and teacher projection."""

import math
from dataclasses import dataclass

from .tensors import TensorRef, TensorStore
from .weight_plan import _validate_unquantized

_TARGET_KEYS = {
    "embed_tokens": (
        "language_model.model.embed_tokens.weight",
        "embed.weight",
        "transformer.wte.weight",
        "model.llm.embed.weight",
        "model.word_embeddings.weight",
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
    ),
    "lm_head": (
        "language_model.lm_head.weight",
        "head.weight",
        "model.llm.unembed.weight",
        "model.language_model.lm_head.weight",
        "model.lm_head.weight",
        "lm_head.weight",
    ),
}


@dataclass(frozen=True)
class _ScaledTensorRef(TensorRef):
    """Dory tables in the draft's RMS coordinates. Keep global metadata."""

    factor: float
    scale: TensorRef | None = None

    def read(self, region=None):
        weight = super().read(region)
        if self.scale is None:
            return (weight.float() * self.factor).to(weight.dtype)
        gain = self.scale.read(None if region is None else (region[0],)).float()
        if not (gain.isfinite() & (gain > 0)).all():
            raise ValueError("Invalid Dory lm_head.logit_scale")
        return (weight.float() * (gain[:, None] / self.factor)).to(weight.dtype)


@dataclass(frozen=True)
class _NormalizedEmbeddingRef(TensorRef):
    norm: TensorRef
    eps: float

    def read(self, region=None):
        # Even Shard(1) needs the RMS of the whole row before slicing columns.
        rows = None if region is None else (region[0], slice(None))
        weight = super().read(rows)
        gain = self.norm.read().float()
        if not gain.isfinite().all():
            raise ValueError("Non-finite Inkling2 embed_norm")
        x = weight.float()
        x = x * (x.square().mean(-1, keepdim=True) + self.eps).rsqrt() * gain
        if region is not None and len(region) > 1:
            x = x[..., region[1]]
        return x.to(weight.dtype)


def _inkling_table(refs, config, name, ref):
    shape = (
        config.get("padded_vocab_size") or config["vocab_size"],
        config["hidden_size"],
    )
    if ref.info.shape != shape or not ref.info.dtype.is_floating_point:
        raise ValueError(f"Invalid Inkling2 table {ref.key}")
    if name == "lm_head":
        return ref
    norm = refs.get("model.llm.embed_norm.weight")
    eps = config.get("rms_norm_eps")
    if (
        norm is None
        or norm.info.shape != shape[1:]
        or not norm.info.dtype.is_floating_point
        or eps != 1e-6
    ):
        raise ValueError("Invalid Inkling2 embed_norm or epsilon")
    _validate_unquantized(norm.key, norm)
    return _NormalizedEmbeddingRef(ref.store, ref.key, norm, eps)


def _dory_table(refs, config, name, ref):
    shape = (config["vocab_size"], config["hidden_size"])
    if ref.info.shape != shape or not ref.info.dtype.is_floating_point:
        raise ValueError(f"Invalid Dory table {ref.key}")
    root = math.sqrt(shape[1])
    if name == "embed_tokens":
        return _ScaledTensorRef(ref.store, ref.key, root)
    std = config.get("initializer_range")
    scale = refs.get("lm_head.logit_scale")
    if scale is None or not isinstance(std, (float, int)) or not 0 < std < math.inf:
        raise ValueError(
            "Dory requires lm_head.logit_scale and positive initializer_range"
        )
    _validate_unquantized(scale.key, scale)
    if scale.info.shape != shape[:1] or not scale.info.dtype.is_floating_point:
        raise ValueError("Invalid Dory lm_head.logit_scale metadata")
    return _ScaledTensorRef(ref.store, ref.key, std * root, scale)


def _raven_table(config, name, ref):
    width = (
        config.get("hidden_size")
        if "hidden_size" in config
        else config.get("n_embd")
    )
    vocab = config.get("padded_vocab_size") or config.get("vocab_size")
    shape = (vocab, width)
    if ref.info.shape != shape or not ref.info.dtype.is_floating_point:
        raise ValueError(f"Invalid huginn_raven table {ref.key}")
    if name == "embed_tokens":
        init_values = config.get("init_values") or {}
        scale = init_values.get("embed_scale", 1.0)
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (float, int))
            or not 0 < float(scale) < math.inf
        ):
            raise ValueError("huginn_raven requires finite positive embed_scale")
        scale = float(scale)
        if scale != 1.0:
            return _ScaledTensorRef(ref.store, ref.key, scale)
    return ref


class TargetWeights(TensorStore):
    def __init__(self, source, *, cache_dir=None, keys=None):
        from .resolve import resolve_directory, target_configuration

        super().__init__(resolve_directory(source, cache_dir=cache_dir))
        self.config = target_configuration(self.root)
        self.keys = keys or {}
        self._tables = {}

    def read(self, key, region=None):
        if region is not None:
            return super().read(key, region)
        if key not in self._tables:
            self._tables[key] = super().read(key)
        return self._tables[key]

    def resolve(self, name):
        return resolve_target_tensor(self, self.config, name)


def resolve_target_tensor(store, config, name):
    refs = store.refs()
    overrides = store.keys if isinstance(store, TargetWeights) else {}
    dory = config.get("model_type") == "dory"

    inkling = config.get("model_type") in ("inkling2_loop", "inkling2_loop_text")

    def keys_for(module):
        if inkling and module not in overrides:
            key = {"embed_tokens": "embed", "lm_head": "unembed"}[module]
            return (f"model.llm.{key}.weight",)
        if dory and module == "embed_tokens" and module not in overrides:
            return ("backbone.embeddings.weight",)
        return (overrides[module],) if module in overrides else _TARGET_KEYS[module]

    def candidates(module):
        return [key for key in keys_for(module) if key in refs]

    found = candidates(name)
    if (
        name == "lm_head"
        and not dory
        and not inkling
        and not found
        and name not in overrides
        and _ties_word_embeddings(config)
    ):
        found = candidates("embed_tokens")
    if len(found) != 1:
        raise ValueError(
            f"{name}: expected one target key of {list(keys_for(name))}, found {found}"
        )
    ref = refs[found[0]]
    _validate_unquantized(name, ref)
    if inkling:
        return _inkling_table(refs, config, name, ref)
    if dory:
        return _dory_table(refs, config, name, ref)
    if config.get("model_type") == "huginn_raven":
        return _raven_table(config, name, ref)
    return ref


def _ties_word_embeddings(config):
    if "tie_word_embeddings" in config:
        return config["tie_word_embeddings"] is True
    if config.get("model_type") == "huginn_raven" and "tie_embeddings" in config:
        return config["tie_embeddings"] is True
    # serialized configs omit values equal to the class default (Gemma ties)
    from transformers import CONFIG_MAPPING

    model_type = config.get("model_type")
    return model_type in CONFIG_MAPPING and (
        CONFIG_MAPPING[model_type]().tie_word_embeddings is True
    )
