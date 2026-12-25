"""CPU coverage of huginn_raven (Raven-Llama-3.2 & Huginn-3.5B) bindings, presets, and DTensor slices."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import save_file

from specforge.checkpoint import apply_weight_plan, make_weight_plan, save_draft
from specforge.checkpoint.target import TargetWeights
from specforge.config.draft.codec import parse_draft
from specforge.export.model import export_draft
from specforge.loading import initialize_draft, load_draft

PRESETS = Path(__file__).parents[1] / "specforge/config/draft/presets"
RAVEN_PRESET = PRESETS / "raven-llama-3.2-dflash2.yaml"
HUGINN_PRESET = PRESETS / "huginn-3.5b-dflash2.yaml"

RAVEN_CFG = dict(
    model_type="huginn_raven",
    n_layers_in_prelude=4,
    n_layers_in_recurrent_block=6,
    n_layers_in_coda=4,
    n_layers=14,
    mean_recurrence=32,
    n_embd=32,
    vocab_size=65,
    tie_embeddings=False,
    init_values=dict(embed_scale=1.0, std=0.0087),
)

HUGINN_SCALE = 72.6636084983398
HUGINN_CFG = dict(
    model_type="huginn_raven",
    n_layers_in_prelude=2,
    n_layers_in_recurrent_block=4,
    n_layers_in_coda=2,
    n_layers=8,
    mean_recurrence=32,
    n_embd=32,
    vocab_size=65,
    tie_embeddings=True,
    init_values=dict(embed_scale=HUGINN_SCALE, std=0.0087),
)

E, W = "transformer.wte.weight", "lm_head.weight"


def _tiny(preset, target_cfg, *, heads=4, kv_heads=1, head_dim=8, ffn=64):
    data = yaml.safe_load(preset.read_text())
    data.update(hidden_size=32, vocab_size=65, draft_vocab_size=65)
    data["spec_config"]["target_features"]["hidden_size"] = 32
    data["spec_config"]["target_features"]["mask_token_id"] = 18
    data["attention_configs"]["sliding_attention"].update(
        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim
    )
    data["mlp_configs"]["default"]["intermediate_size"] = ffn
    return parse_draft(data, target_config=target_cfg)


def _checkpoint(folder, cfg, *, include_head=True, dtype=torch.bfloat16, **override):
    gen = torch.Generator().manual_seed(23)
    tensors = {E: torch.randn((65, 32), dtype=dtype, generator=gen)}
    if include_head:
        tensors[W] = (
            tensors[E].clone()
            if cfg.get("tie_embeddings")
            else torch.randn((65, 32), dtype=dtype, generator=gen)
        )
    save_file(tensors, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(dict(cfg, **override)))
    return tensors


def test_presets_and_taps():
    raven = parse_draft(
        yaml.safe_load(RAVEN_PRESET.read_text()),
        target_config=dict(RAVEN_CFG, n_embd=2048, vocab_size=128256),
    )
    assert raven.target_bindings == ("embed_tokens", "lm_head")
    assert not raven.tie_word_embeddings
    assert raven.spec_config.target_features.target_layer_ids == (1, 50, 99, 148, 197)
    assert raven.spec_config.target_features.mask_token_id == 128002
    assert raven.spec_config.selector_top_k == 32
    assert raven.rope_parameters.rope_type == "llama3"

    huginn = parse_draft(
        yaml.safe_load(HUGINN_PRESET.read_text()),
        target_config=dict(HUGINN_CFG, n_embd=5280, vocab_size=65536),
    )
    assert huginn.target_bindings == ("embed_tokens", "lm_head")
    assert not huginn.tie_word_embeddings
    assert huginn.max_position_embeddings == 4096
    assert huginn.spec_config.target_features.target_layer_ids == (1, 33, 65, 97, 129)
    assert huginn.spec_config.target_features.mask_token_id == 65516
    assert huginn.spec_config.selector_top_k == 16
    attn = huginn.attention_configs["sliding_attention"]
    assert (attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim) == (
        40,
        8,
        128,
    )
    assert huginn.mlp_configs["default"].intermediate_size == 10240

    taps_r = raven.spec_config.target_features
    with pytest.raises(ValueError):
        taps_r.validate_target(dict(RAVEN_CFG, n_embd=2048, mean_recurrence=16))
    with pytest.raises(ValueError):
        taps_r.validate_target(dict(RAVEN_CFG, n_embd=2048, post_kv_repeats=32))
    for bad in [(199,), (200,), (-1,), (1, 1), (5, 2), ()]:
        with pytest.raises(ValueError):
            replace(taps_r, target_layer_ids=bad).validate_target(
                dict(RAVEN_CFG, n_embd=2048)
            )

    taps_h = huginn.spec_config.target_features
    with pytest.raises(ValueError):
        taps_h.validate_target(dict(HUGINN_CFG, n_embd=5280, mean_recurrence=16))
    with pytest.raises(ValueError):
        replace(taps_h, target_layer_ids=(131,)).validate_target(
            dict(HUGINN_CFG, n_embd=5280)
        )


def test_raven_untied_binding_and_export(tmp_path):
    raw = _checkpoint(tmp_path, RAVEN_CFG, include_head=True)
    store = TargetWeights(tmp_path)
    cfg = _tiny(RAVEN_PRESET, RAVEN_CFG)
    model = initialize_draft(cfg, target=store, dtype=torch.bfloat16)
    save_draft(model, tmp_path / "draft")
    restored = load_draft(tmp_path / "draft", target=tmp_path, dtype=torch.bfloat16)
    for name, expected in (("embed_tokens", raw[E]), ("lm_head", raw[W])):
        ref = store.resolve(name)
        assert torch.equal(ref.read(), expected)
        for draft in (model, restored):
            bound = draft.get_submodule(name).weight
            assert torch.equal(bound, expected) and not bound.requires_grad
            assert name + ".weight" not in draft.state_dict()
    export_draft(
        tmp_path / "draft",
        tmp_path / "out",
        converter="sglang",
        target_model=str(tmp_path),
    )
    out_cfg = json.loads((tmp_path / "out/config.json").read_text())
    assert out_cfg["dflash_config"]["selector_top_k"] == 32
    assert out_cfg["dflash_config"]["target_layer_ids"] == [1, 50, 99, 148, 197]
    assert out_cfg["rope_scaling"]["rope_type"] == "llama3"


@pytest.mark.parametrize("include_head", [True, False])
def test_huginn_scaled_tied_binding_and_export(tmp_path, include_head):
    raw = _checkpoint(tmp_path, HUGINN_CFG, include_head=include_head)
    store = TargetWeights(tmp_path)
    expected_emb = (raw[E].float() * HUGINN_SCALE).bfloat16()
    expected_head = raw[W] if include_head else raw[E]
    cfg = _tiny(HUGINN_PRESET, HUGINN_CFG)
    model = initialize_draft(cfg, target=store, dtype=torch.bfloat16)
    save_draft(model, tmp_path / "draft")
    restored = load_draft(tmp_path / "draft", target=tmp_path, dtype=torch.bfloat16)
    for name, expected in (("embed_tokens", expected_emb), ("lm_head", expected_head)):
        ref = store.resolve(name)
        for region in (None, (slice(5, 41), slice(3, 19)), (slice(0, 0), slice(2, 6))):
            assert torch.equal(ref.read(region), expected if region is None else expected[region])
        for draft in (model, restored):
            bound = draft.get_submodule(name).weight
            assert torch.equal(bound, expected) and not bound.requires_grad
            assert name + ".weight" not in draft.state_dict()
    export_draft(
        tmp_path / "draft",
        tmp_path / "out",
        converter="sglang",
        target_model=str(tmp_path),
    )
    out_cfg = json.loads((tmp_path / "out/config.json").read_text())
    assert out_cfg["max_position_embeddings"] == 4096
    assert out_cfg["dflash_config"]["selector_top_k"] == 16
    assert out_cfg["dflash_config"]["target_layer_ids"] == [1, 33, 65, 97, 129]


@pytest.mark.parametrize("bad_scale", [0, -1.0, float("nan"), float("inf"), True, "bad"])
def test_huginn_invalid_embed_scale(tmp_path, bad_scale):
    _checkpoint(tmp_path, HUGINN_CFG, init_values=dict(embed_scale=bad_scale))
    with pytest.raises(ValueError):
        TargetWeights(tmp_path).resolve("embed_tokens")


def _distributed(rank, folder):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor

    dist.init_process_group(
        "gloo", init_method=(folder / "rendezvous").as_uri(), rank=rank, world_size=2
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        target = TargetWeights(folder)
        for placement in (Shard(0), Shard(1), Replicate()):
            model = initialize_draft(
                _tiny(HUGINN_PRESET, HUGINN_CFG), target=target, dtype=torch.bfloat16
            )
            refs = {
                name: target.resolve(name)
                for name in model.config.draft.target_bindings
            }
            for name in refs:
                module = model.get_submodule(name)
                local = distribute_tensor(
                    torch.zeros_like(module.weight), mesh, [placement]
                )
                module.weight = torch.nn.Parameter(local, requires_grad=False)
            plan = make_weight_plan(
                model, {}, bindings=refs, allow_new=model.state_dict()
            )
            apply_weight_plan(model, plan)
            for name, ref in refs.items():
                assert torch.equal(
                    model.get_submodule(name).weight.full_tensor(), ref.read()
                )
    finally:
        dist.destroy_process_group()


def test_huginn_distributed(tmp_path):
    _checkpoint(tmp_path, HUGINN_CFG, include_head=True)
    torch.multiprocessing.spawn(_distributed, args=(tmp_path,), nprocs=2)
