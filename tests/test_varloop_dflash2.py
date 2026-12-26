"""CPU differential checks for Inkling2/VarLoop projection, binding and export."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import save_file

from specforge.algorithms.objectives import build_objective_model
from specforge.checkpoint import apply_weight_plan, make_weight_plan, save_draft
from specforge.checkpoint.target import TargetWeights
from specforge.config.draft.codec import parse_draft
from specforge.export.model import export_draft
from specforge.loading import initialize_draft, load_draft
from specforge.modeling import build_draft_model

PRESET = (
    Path(__file__).parents[1] / "specforge/config/draft/presets/varloop-dflash2.yaml"
)
TEXT = {
    "model_type": "inkling2_loop_text",
    "num_hidden_layers": 24,
    "hidden_size": 2304,
    "vocab_size": 201024,
    "unpadded_vocab_size": 200058,
    "rms_norm_eps": 1e-6,
    "final_logit_softcapping": 30.0,
    "loop_config": {
        "core_start": 6,
        "core_end": 18,
        "is_varloop": True,
        "num_passes": 3,
    },
}
E, N, H = (
    "model.llm." + name + ".weight" for name in ("embed", "embed_norm", "unembed")
)


def config(text=TEXT):
    data = yaml.safe_load(PRESET.read_text())
    if text["hidden_size"] == 32:
        data.update(hidden_size=32, vocab_size=65, draft_vocab_size=65)
        data["spec_config"]["target_features"].update(hidden_size=32, mask_token_id=58)
        data["target_logit_transform"]["valid_vocab_size"] = 60
        data["attention_configs"]["sliding_attention"].update(
            num_attention_heads=4, num_key_value_heads=1, head_dim=8
        )
        data["mlp_configs"]["default"]["intermediate_size"] = 64
    return parse_draft(data, target_config=text)


def checkpoint(folder):
    torch.manual_seed(7)
    tensors = {k: torch.randn(65, 32).bfloat16() for k in (E, H)}
    tensors[N] = torch.randn(32).bfloat16()
    tensors[E][1].zero_()
    tensors[H][60:] = 999
    text = dict(TEXT, hidden_size=32, vocab_size=65, unpadded_vocab_size=60)
    (folder / "config.json").write_text(
        json.dumps({"model_type": "inkling2_loop", "text_config": text})
    )
    save_file(tensors, folder / "model.safetensors")
    return tensors


def test_real_preset_and_depth():
    cfg = config()
    model = build_draft_model(cfg, device="meta", dtype=torch.bfloat16)
    assert sum(t.numel() for t in model.state_dict().values()) == 494983424
    spec = cfg.spec_config
    assert (
        spec.selector_top_k,
        spec.selector_rank,
        spec.target_features.mask_token_id,
    ) == (16, 256, 200056)
    for depth, ids in [
        (3, (5, 23, 41, 48)),
        (4, (5, 29, 53, 60)),
        (5, (5, 35, 65, 72)),
    ]:
        assert (
            spec.target_features.resolve_inkling_layers(TEXT, num_passes=depth) == ids
        )
    for overrides in [
        {"core_start": 7},
        {"num_passes": 6},
        {"num_passes": 4, "is_varloop": False},
    ]:
        with pytest.raises(ValueError):
            config(dict(TEXT, loop_config=dict(TEXT["loop_config"], **overrides)))
    for overrides in [
        {"final_logit_softcapping": 29.0},
        {"unpadded_vocab_size": 201024},
    ]:
        with pytest.raises(ValueError):
            config(dict(TEXT, **overrides))


def test_normalized_bindings_and_export(tmp_path):
    raw = checkpoint(tmp_path)
    store = TargetWeights(tmp_path)
    cfg = config(store.config)
    model = initialize_draft(cfg, target=store, dtype=torch.bfloat16)
    x = raw[E].float()
    expected = (torch.nn.functional.rms_norm(x, (32,), raw[N].float(), 1e-6)).bfloat16()
    ref = store.resolve("embed_tokens")
    for region in (
        (slice(3, 12), slice(7, 21)),
        (slice(0, 0), slice(0, 1)),
        (slice(None), slice(4, 5)),
    ):
        assert torch.equal(ref.read(region), expected[region])
    save_draft(model, tmp_path / "draft")
    restored = load_draft(tmp_path / "draft", target=tmp_path, dtype=torch.bfloat16)
    for m in (model, restored):
        assert torch.equal(m.embed_tokens.weight, expected)
        assert torch.equal(m.lm_head.weight, raw[H])
        assert (
            not m.lm_head.weight.requires_grad
            and not m.embed_tokens.weight.requires_grad
        )
    export_draft(
        tmp_path / "draft",
        tmp_path / "out",
        converter="sglang",
        target_model=str(tmp_path),
    )
    conf = json.loads((tmp_path / "out/config.json").read_text())
    out = conf["dflash_config"]
    assert conf["num_target_layers"] == 48 and out["target_layer_ids"] == [
        5,
        23,
        41,
        48,
    ]
    assert (
        out["capture_final_norm"] and out["selector_softcap_mode"] == "after_correction"
    )
    assert out["valid_vocab_size"] == 60 and out["final_logit_softcapping"] == 30.0


def test_ce_and_corrected_selector(tmp_path):
    raw = checkpoint(tmp_path)
    store = TargetWeights(tmp_path)
    m = initialize_draft(config(store.config), target=store, dtype=torch.float32)
    x = torch.full((1, 3, 32), 100.0)
    out = m.project(x)
    logits = x @ raw[H][:60].float().T
    assert torch.equal(out["selector_logits"], logits)
    assert torch.equal(out["logits"], 30 * torch.tanh(logits / 30))
    assert torch.equal(m.lm_head(x), out["logits"])
    unary, ids = logits.topk(16)
    sel = m.candidate_selector
    with torch.no_grad():
        sel.successor_codebook.normal_()
    pred = torch.tensor([[1, 2, 3]])
    scores = sel.score_candidates(
        candidate_ids=ids, unary_logits=unary, hidden_states=x, predecessor_ids=pred
    )
    delta = torch.einsum(
        "btr,b t k r->btk",
        sel.predecessor_codebook[pred] * sel.hidden_projection(x),
        sel.successor_codebook[ids],
    )
    torch.testing.assert_close(scores, 30 * torch.tanh((unary + delta) / 30))
    lattice = sel.build_lattice(
        candidate_ids=ids,
        unary_logits=unary,
        hidden_states=x,
        anchor_token_ids=pred[:, 0],
    )
    torch.testing.assert_close(lattice[:, 0, 0], scores[:, 0])
    runtime = build_objective_model(
        m,
        name="dflash2",
        options={"num_anchors": 2},
        loss={
            "execution": {"chunk_size": 1},
            "terms": {"selector": {"coefficient": 1.0}},
        },
        weighting={"kind": "exponential", "gamma": 7.0},
        frozen_modules=(m.embed_tokens, m.lm_head),
    )
    batch = {
        "input_ids": torch.arange(24)[None],
        "attention_mask": torch.ones(1, 24, dtype=torch.long),
        "loss_mask": torch.ones(1, 24, dtype=torch.long),
        "hidden_states": torch.randn(1, 24, 128),
    }
    result = runtime(batch, step=0, total_steps=100)
    assert torch.isfinite(result.loss)
    result.loss.backward()
    assert torch.isfinite(sel.successor_codebook.grad).all()


def test_invalid_embed_norm(tmp_path):
    raw = checkpoint(tmp_path)
    del raw[N]
    save_file(raw, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="embed_norm"):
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
                config(target.config), target=target, dtype=torch.bfloat16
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


def test_inkling_distributed(tmp_path):
    checkpoint(tmp_path)
    torch.multiprocessing.spawn(_distributed, args=(tmp_path,), nprocs=2)
