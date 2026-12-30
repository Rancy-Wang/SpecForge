"""Differential tests of the opt-in path on a real two-layer DFlash2."""

import pytest
import torch

from specforge.algorithms.objectives.execution import accepted_draft_tokens
from specforge.algorithms.objectives.lcsh import phases, plan, prepare, relative_tail
from specforge.algorithms.objectives.losses import PositionWeighting
from specforge.modeling.draft.models.dflash2 import DFlash2Output
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_modeling.test_canonical_dflash2 import dflash2_config


def batch(t=25):
    return {
        "input_ids": torch.arange(t)[None] % 61,
        "attention_mask": torch.ones(1, t, dtype=torch.bool),
        "loss_mask": torch.ones(1, t),
        "hidden_states": torch.randn(1, t, 64),
    }


def given(anchors, h, w, t=25):
    data = batch(t)
    a = torch.tensor([anchors])
    return dict(
        data,
        anchors=a,
        anchor_keep=torch.ones_like(a, dtype=torch.bool),
        lcsh_h=torch.tensor([h]),
        lcsh_off=torch.ones_like(a, dtype=torch.bool),
        lcsh_w=torch.full_like(a, w),
    )


@pytest.mark.parametrize("h", [1, 2, 3, 4])
@pytest.mark.parametrize("w", [7, 8])
def test_relative_loss_and_adt(h, w):
    data = given([2, 3], [h, h], w)
    b, _ = prepare(dflash2_config(), data)
    assert b.input_ids[0, :8].tolist() == list(range(2, 2 + h)) + [63] * (8 - h)
    assert b.weights[0, 0].tolist() == [0] * h + [1] * (w - h) + [0] * (8 - w)
    assert (
        phases(data["lcsh_h"])[0, 0].tolist()
        == [None, [-1] * 3, [1, -1, -1], [2, 3, -1], [1, 2, 3]][h]
    )
    x = torch.arange(16.0).reshape(1, 16, 1).requires_grad_()
    out, v = relative_tail(DFlash2Output(hidden_states=x), b, data["lcsh_h"])
    n = w - h
    assert v.predecessors[0, 0, 1] == 2 + h - 1 and v.label_positions[0, 0, 1] == 2 + h
    assert out.hidden_states[0, 1].item() == h
    weights = PositionWeighting(kind="exponential", gamma=7.0)(
        v.weights, torch.arange(8) - 1
    )
    torch.testing.assert_close(
        weights[0, 0, 1 : 1 + n], torch.exp(-torch.arange(n) / 7)
    )
    (weights * out.hidden_states.view_as(weights)).sum().backward()
    assert x.grad.view(2, 8)[0].nonzero().flatten().tolist() == list(range(h, w))
    hits = torch.ones(2, 8, dtype=torch.bool)
    hits[0, 2] = False
    assert accepted_draft_tokens(hits, v.weights[0].bool(), torch.arange(8) > 0) == (
        1 + n,
        2,
    )


@pytest.mark.parametrize("a", [1, 2047, 2048, 2049, 4096])
def test_window_locality_and_rope(a):
    b = given([a, a + 1], [4, 3], 7, t=a + 10)
    b.pop("lcsh_off")
    b["attention_mask"][0, 0] = a == 2048
    b["lcsh_shallow"] = torch.randn(1, 2, 3, 64)
    b["lcsh_shallow"][0, 1, 2] = float("nan")
    b["lcsh_valid"] = torch.tensor([[[True, True, True], [True, True, False]]])
    blocks, values = prepare(dflash2_config(), b)
    assert values.isfinite().all()
    layout = blocks.layer_inputs[0].attention_layout
    t = a + 10
    assert layout.key_positions[0, t : t + 6].tolist() == [
        a,
        a + 1,
        a + 2,
        a + 1,
        a + 2,
        a + 3,
    ]
    q = torch.arange(16)[:, None]
    k = torch.arange(t + 6 + 16)
    oracle = torch.zeros(16, len(k), dtype=torch.bool)
    for i in range(16):
        root = a + i // 8
        lo = max(0, root + i % 8 - 2047)
        oracle[i, lo:root] = b["attention_mask"][0, lo:root]
        oracle[i, [t, t + 1, t + 2] if i < 8 else [t + 3, t + 4]] = True
        start = t + 6 + (i // 8) * 8
        oracle[i, start : start + 8] = True
    mod = layout.mask_mod(is_causal=False, sliding_window=2048)
    z = torch.tensor(0)
    assert torch.equal(oracle, mod(z, z, q, k))
    assert not mod(z, z, torch.tensor(17), torch.tensor(t + 64))
    assert torch.equal(
        layout.visibility.compute_visibility()[0, 0],
        layout.mask_mod(is_causal=False, sliding_window=None)(z, z, q, k),
    )


def test_invalid_anchor_eos_gap_and_determinism():
    b = given([1, 7, 23, 24], [4, 2, 4, 1], 8)
    b["loss_mask"][0, 5] = 0
    b["loss_mask"][0, 11] = 0
    blk, _ = prepare(dflash2_config(), b)
    assert blk.keep.tolist() == [[False, True, False, False]]
    assert blk.weights[0, 1].nonzero().flatten().tolist() == [2, 3]
    assert not blk.weights[0, [0, 2, 3]].any()
    a = plan(b, ["sample"], 1, num_anchors=8)
    padded = batch(90)
    padded["loss_mask"][:, :25] = b["loss_mask"]
    padded["attention_mask"][:, 25:] = False
    again = plan(padded, ["sample"], 1, num_anchors=8)
    assert all(torch.equal(a[k], again[k]) for k in a)
    assert not torch.equal(
        a["anchors"], plan(b, ["sample"], 2, num_anchors=8)["anchors"]
    )
    with pytest.raises(ValueError):
        plan(b, ["sample"], 1, head=5)


@pytest.mark.parametrize("masked_capture", [False, True])
def test_pure_loss_adt_and_gradient_exact(masked_capture):
    _, runtime = build_runtime(
        "DFlash2DraftModel", weighting={"kind": "exponential", "gamma": 7.0}
    )
    data = given([2, 5, 8], [1, 1, 1], 8)
    if masked_capture:
        del data["lcsh_off"]
        data["loss_mask"][0, 7] = 0
        data["lcsh_valid"] = torch.zeros(1, 3, 3, dtype=torch.bool)
        data["lcsh_shallow"] = torch.full((1, 3, 3, 64), float("nan"))
        data["lcsh_slots"] = torch.arange(0)
        blocks, ctx = prepare(dflash2_config(), data)
        assert ctx is data["hidden_states"]
        assert blocks.weights[0, 0, 5:7].tolist() == [0, 1]
        with pytest.raises(RuntimeError, match="stale shallow width"):
            prepare(dflash2_config(), dict(data, lcsh_slots=torch.arange(3)))

    def run(d):
        runtime.zero_grad(set_to_none=True)
        res = runtime(d, step=0, total_steps=4)
        res.loss.backward()
        return (
            res.loss.detach(),
            res.ratios,
            {
                k: v.grad.clone()
                for k, v in runtime.named_parameters()
                if v.grad is not None
            },
        )

    a = run({k: v for k, v in data.items() if not k.startswith("lcsh_")})
    b = run(data)
    torch.testing.assert_close(
        a, (b[0], {k: b[1][k] for k in a[1]}, b[2]), rtol=0, atol=0
    )
    assert b[1]["accepted_draft_tokens"][1] == 3 and a[2]


def test_extra_context_cannot_cross_blocks_or_use_stale_rows():
    cfg, runtime = build_runtime(
        "DFlash2DraftModel", loss={"execution": {"chunk_size": 1}}
    )
    d = given([2, 2], [4, 2], 7)
    d.pop("lcsh_off")
    d["lcsh_valid"] = phases(d["lcsh_h"]) > 0
    d["lcsh_shallow"] = torch.randn(1, 2, 3, 64)

    def forward():
        b, c = prepare(cfg, d)
        return runtime.draft_model(
            b.input_ids, c, b.layer_inputs, output_logits=False
        ).hidden_states

    original = forward()
    d["lcsh_shallow"][0, 0].neg_()
    d["lcsh_shallow"][0, 1, 1:] = float("nan")
    alt = forward()
    assert not torch.equal(original[:, :8], alt[:, :8])
    torch.testing.assert_close(original[:, 8:], alt[:, 8:], atol=0, rtol=0)
    result = runtime(d, step=0, total_steps=10)
    assert result.ratios["accepted_draft_tokens"][1] == 2
    assert result.ratios["first_tail_acc"][1] == 2
    assert result.ratios["tail_recall_at_k"][1] == 8
    result.loss.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in runtime.parameters() if p.grad is not None
    )


def test_conv_is_causal_and_resets():
    _, runtime = build_runtime("DFlash2DraftModel")
    conv = runtime.draft_model.backbone.layers[0].attention_conv
    with torch.no_grad():
        for p in conv.parameters():
            p.uniform_(-0.2, 0.2)
    x = torch.randn(2, 16, 32)
    y = conv.prepare(x)[0]
    x[:, 7] += 8
    z = conv.prepare(x)[0]
    assert torch.equal(y[:, :7], z[:, :7]) and torch.equal(y[:, 8:], z[:, 8:])
    assert not torch.equal(y[:, 7], z[:, 7])


def test_capture_is_mandatory_and_anchor_is_final():
    cfg, runtime = build_runtime("DFlash2DraftModel")
    x = given([1, 3], [4, 3], 8)
    del x["lcsh_off"]
    with pytest.raises(ValueError, match="missing LCSH"):
        prepare(cfg, x)
    x["lcsh_shallow"] = torch.zeros(1, 2, 3, 64)
    x["lcsh_valid"] = torch.ones(1, 2, 3, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="misaligned"):
        prepare(cfg, x)
    x["lcsh_valid"] = phases(x["lcsh_h"]) > 0
    runtime.anchor_sampling = "host"
    with pytest.raises(ValueError, match="resampling"):
        runtime(x, step=0, total_steps=1)


def test_eos_remaining_and_cross_batch_isolation():
    d = {
        k: v.repeat(2, *([1] * (v.ndim - 1)))
        for k, v in given([2, 4], [3, 4], 8).items()
    }
    d.pop("lcsh_off")
    d["input_ids"][1, 5] = 2
    d["attention_mask"][1, 6:] = False
    d["anchor_keep"][1, 1] = False
    d["lcsh_valid"] = (phases(d["lcsh_h"]) > 0) & d["anchor_keep"][..., None]
    d["lcsh_shallow"] = torch.randn(2, 2, 3, 64)
    b, _ = prepare(dflash2_config(), d)
    assert b.weights.sum(-1).tolist() == [[5, 4], [1, 0]]
    assert b.labels[1, 0, 3] == 2
    mask = b.layer_inputs[0].attention_layout.visibility.compute_visibility()
    assert mask[0, 0, 8, 28] and not mask[1, 0, 8].any()
    assert not mask[1, 0, 0, 28]
    assert b.predecessors[0, 0, 3] == 4
