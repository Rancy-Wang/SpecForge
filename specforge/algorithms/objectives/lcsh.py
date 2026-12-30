"""Opt-in LCSH block planning and relative-tail views for the eight-slot draft."""

from dataclasses import replace

import torch

from specforge.modeling.draft.layers.attention.masks import (
    AttentionLayout,
    ShallowContextBlocks,
)
from specforge.modeling.draft.layers.inputs import LayerInputs

from .inputs import gather, host_anchor_inputs, prepare_blocks, valid_tokens

HEAD_PRIOR = (0.22, 0.02, 0.25, 0.51)


def phases(h):
    """Return per-head-slot phase (-1 is invisible), including P1-reset live."""
    slot = torch.arange(3, device=h.device)
    return torch.where(
        slot < h[..., None] - 1, slot + 1 + (h == 3).long()[..., None], -1
    )


def _continuous(batch, anchors):
    valid = valid_tokens(batch)
    pos = anchors[..., None] + torch.arange(8, device=anchors.device)
    return (
        ((pos >= 0) & (pos < valid.size(1)) & gather(valid, pos))
        .long()
        .cumprod(-1)
        .bool()
    )


def plan(
    batch,
    sample_ids,
    epoch,
    *,
    seed=42,
    num_anchors=512,
    head=None,
    width=None,
    prior=HEAD_PRIOR,
):
    """Choose before capture. Condition h on a real first tail, never on clamped IDs."""
    if head not in (None, 1, 2, 3, 4) or width not in (None, 7, 8):
        raise ValueError("invalid LCSH head or verify width")
    if batch["input_ids"].device.type != "cpu":
        raise ValueError("plan LCSH on host before capturing features")
    result = host_anchor_inputs(
        batch,
        num_anchors=num_anchors,
        seed=seed,
        sample_ids=sample_ids,
        epoch=epoch,
        draws_per_anchor=2,
    )
    u, v = result.pop("anchor_draws").unbind(-1)
    available = _continuous(batch, result["anchors"]).sum(-1) - 1
    if head is None:
        p = torch.as_tensor(prior, dtype=torch.float64)
        if (
            p.shape != (4,)
            or not (p >= 0).all()
            or not torch.isfinite(p).all()
            or p[0] <= 0
        ):
            raise ValueError("invalid head distribution")
        cdf = (p * (torch.arange(1, 5) <= available[..., None])).cumsum(-1)
        h = 1 + (
            u[..., None].double().clamp_max(1 - 1e-12) * cdf[..., -1:] >= cdf[..., :3]
        ).sum(-1)
        h = h.masked_fill(~result["anchor_keep"], 1)
    else:
        h = torch.full_like(available, head)
    result["anchor_keep"] = result["anchor_keep"] & (available >= h)
    w = 7 + (v < 0.6).long() if width is None else torch.full_like(h, width)
    # Encode the context width in a host tensor shape, like anchor_capacity.
    # This avoids a data-dependent device synchronization during training.
    slots = 3 if ((h > 1) & result["anchor_keep"]).any() else 0
    return dict(result, lcsh_h=h, lcsh_w=w, lcsh_slots=torch.arange(slots))


def prepare(config, batch):
    """One shared fusion on [R4 | local shallow]. Noise always has eight slots."""
    spec = config.spec_config
    if spec.block.block_size != 8 or spec.mtp is not None:
        raise ValueError("LCSH requires plain eight-slot DFlash2")
    a, h, w = (batch[k] for k in ("anchors", "lcsh_h", "lcsh_w"))
    if (
        h.shape != a.shape
        or w.shape != a.shape
        or h.dtype != torch.long
        or w.dtype != torch.long
    ):
        raise ValueError("head and width must be integer [batch, anchors]")
    torch._assert_async(
        ((h >= 1) & (h <= 4) & (w >= 7) & (w <= 8)).all(), "invalid LCSH h/W"
    )
    valid = _continuous(batch, a)
    keep = batch["anchor_keep"] & (valid.sum(-1) > h)
    blocks = prepare_blocks(config, dict(batch, anchor_keep=keep))
    j = torch.arange(8, device=a.device)
    ids = torch.where(
        (j < h[..., None]) & keep[..., None],
        blocks.labels,
        spec.target_features.mask_token_id,
    )
    weights = (
        valid & keep[..., None] & (j >= h[..., None]) & (j < w[..., None])
    ).float()
    # Pure W8 permits per-token supervision following a gap. Keep its exact mask.
    weights = torch.where(((h == 1) & (w == 8))[..., None], blocks.weights, weights)
    blocks = replace(blocks, input_ids=ids.flatten(1), weights=weights)
    context = batch["hidden_states"]
    live = (phases(h) > 0) & keep[..., None]
    if "lcsh_off" in batch:
        if "lcsh_shallow" in batch or "lcsh_valid" in batch:
            raise ValueError("S_off cannot supply shallow rows")
        off = batch["lcsh_off"]
        if off.shape != a.shape or off.dtype != torch.bool:
            raise ValueError("S_off needs an explicit boolean [batch, anchors]")
        torch._assert_async(off.all(), "mixed S_off and live batches")
        return blocks, context
    if "lcsh_shallow" not in batch or "lcsh_valid" not in batch:
        raise ValueError("missing LCSH capture or validity mask")
    shallow = batch["lcsh_shallow"]
    if shallow.shape != (*a.shape, 3, context.size(-1)):
        raise ValueError("shallow rows must be [batch, anchors, 3, features]")
    supplied = batch["lcsh_valid"]
    if supplied.shape != live.shape or supplied.dtype != torch.bool:
        raise ValueError("lcsh_valid must be boolean [batch, anchors, 3]")
    torch._assert_async((supplied == live).all(), "misaligned shallow capture")
    # Even masked keys can change BF16 GEMM/reduction shapes. Reuse Pure's
    # original layout whenever there is no shallow context in the whole batch.
    slots = batch.get("lcsh_slots")
    width = slots.numel() if slots is not None else (3 if live.any() else 0)
    if width not in (0, 3):
        raise ValueError("LCSH needs zero or three shallow slots")
    torch._assert_async(live.any() == (width == 3), "stale shallow width")
    if width == 0:
        return blocks, context
    # Scrub stale branches before RMSNorm. A masked NaN could corrupt the gradient.
    shallow = shallow.masked_fill(~live[..., None], 0).to(context.dtype)
    old = blocks.layer_inputs[0].attention_layout
    kv = old.context_blocks
    local = a[..., None] + j[:width]
    keys = torch.cat(
        [
            old.key_positions[:, : context.size(1)],
            local.flatten(1),
            old.query_positions,
        ],
        1,
    )
    layout = AttentionLayout(
        query_positions=old.query_positions,
        key_positions=keys,
        context_blocks=ShallowContextBlocks(
            block_size=8,
            context_lengths=kv.context_lengths,
            context_valid=torch.cat([kv.context_valid, live.flatten(1)], 1),
            active_blocks=keep,
        ),
    )
    inputs = tuple(
        LayerInputs(position_ids=keys, attention_layout=layout)
        for _ in blocks.layer_inputs
    )
    return replace(blocks, layer_inputs=inputs), torch.cat(
        (context, shallow.flatten(1, 2)), 1
    )


def relative_tail(output, blocks, h):
    """Keep the real predecessor in slot zero. ADT now starts at the first tail."""
    index = h[..., None] - 1 + torch.arange(8, device=h.device)
    take = index.clamp_max(7)
    hidden = output.hidden_states
    view = hidden.reshape(*h.shape, 8, -1)
    shifted = view.gather(2, take[..., None].expand_as(view)).reshape_as(hidden)
    blocks = replace(
        blocks,
        labels=blocks.labels.gather(-1, take),
        predecessors=blocks.predecessors.gather(-1, take),
        label_positions=blocks.label_positions.gather(-1, take),
        weights=blocks.weights.gather(-1, take).masked_fill(index >= 8, 0),
    )
    return replace(output, hidden_states=shifted), blocks
