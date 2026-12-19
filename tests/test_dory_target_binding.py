"""CPU coverage of Dory binding, checkpoint continuation and distributed slices."""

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

PRESET = (
    Path(__file__).parents[1]
    / "specforge/config/draft/presets/dory-1.0-4b-dflash2.yaml"
)
CONFIG = dict(
    model_type="dory",
    n_input_layers=16,
    n_recurrent_layers=40,
    n_output_layers=16,
    n_recurrent_loops=4,
    num_hidden_layers=72,
    hidden_size=32,
    vocab_size=65,
    initializer_range=0.0177,
    recurrent_kv_cache_mode="per_loop",
    tie_word_embeddings=False,
)
E, W, S = "backbone.embeddings.weight", "lm_head.weight", "lm_head.logit_scale"


def tiny():
    data = yaml.safe_load(PRESET.read_text())
    data.update(hidden_size=32, vocab_size=65, draft_vocab_size=65)
    data["spec_config"]["target_features"]["hidden_size"] = 32
    data["attention_configs"]["sliding_attention"].update(
        num_attention_heads=4, num_key_value_heads=1, head_dim=8
    )
    data["mlp_configs"]["default"]["intermediate_size"] = 64
    return parse_draft(data, target_config=CONFIG)


def checkpoint(folder, change=None, **override):
    gen = torch.Generator().manual_seed(17)
    x = {k: torch.randn((65, 32), dtype=torch.bfloat16, generator=gen) for k in (E, W)}
    x[S] = torch.linspace(1, 3, 65, dtype=torch.bfloat16)
    if change:
        change(x)
    save_file(x, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(dict(CONFIG, **override)))
    return x


def test_taps():
    cfg = parse_draft(
        yaml.safe_load(PRESET.read_text()),
        target_config=dict(CONFIG, hidden_size=2560, vocab_size=131072),
    )
    assert (
        cfg.target_bindings == ("embed_tokens", "lm_head")
        and not cfg.tie_word_embeddings
    )
    taps = tiny().spec_config.target_features
    assert taps.target_layer_ids == (7, 47, 67, 87, 94)
    taps.validate_target(CONFIG)
    with pytest.raises(ValueError):
        taps.validate_target(dict(CONFIG, n_recurrent_loops=2))
    for ids in [(95,), (96,), (-1,), (1, 1), (2, 0), ()]:
        with pytest.raises(ValueError):
            replace(taps, target_layer_ids=ids).validate_target(CONFIG)


def test_binding(tmp_path):
    raw = checkpoint(tmp_path)
    store = TargetWeights(tmp_path)
    root = 32**0.5
    expected = {
        "embed_tokens": (raw[E].float() * root).bfloat16(),
        "lm_head": (
            raw[W].float() * (raw[S].float()[:, None] / (0.0177 * root))
        ).bfloat16(),
    }
    model = initialize_draft(tiny(), target=store, dtype=torch.bfloat16)
    save_draft(model, tmp_path / "draft")
    restored = load_draft(tmp_path / "draft", target=tmp_path, dtype=torch.bfloat16)
    for name, weight in expected.items():
        ref = store.resolve(name)
        assert ref.info.shape == (65, 32) and ref.info.dtype == torch.bfloat16
        assert not ref.info.scales and not ref.info.is_meta
        for r in [None, (slice(3, 48), slice(6, 19)), (slice(0, 0), slice(4, 6)), None]:
            assert torch.equal(ref.read(r), weight if r is None else weight[r])
        assert torch.equal(store.read(ref.key), raw[ref.key])
        for draft in (model, restored):
            bound = draft.get_submodule(name).weight
            assert torch.equal(bound, weight) and not bound.requires_grad
            assert name + ".weight" not in draft.state_dict()
    export_draft(
        tmp_path / "draft",
        tmp_path / "out",
        converter="sglang",
        target_model=str(tmp_path),
    )
    cfg = json.loads((tmp_path / "out/config.json").read_text())
    assert cfg["dflash_config"]["selector_top_k"] == 32
    assert cfg["dflash_config"]["target_layer_ids"] == [7, 47, 67, 87, 94]


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x.pop(W),
        lambda x: x.pop(S),
        lambda x: x.update({S: torch.ones(64)}),
        lambda x: x[S].fill_(float("nan")),
        lambda x: x[S].zero_(),
        lambda x: x.update({S: x[S].int()}),
    ],
)
def test_invalid(tmp_path, change):
    checkpoint(tmp_path, change, tie_word_embeddings=True)
    with pytest.raises(ValueError):
        TargetWeights(tmp_path).resolve("lm_head").read()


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
            model = initialize_draft(tiny(), target=target, dtype=torch.bfloat16)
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


def test_distributed(tmp_path):
    checkpoint(tmp_path)
    torch.multiprocessing.spawn(_distributed, args=(tmp_path,), nprocs=2)
