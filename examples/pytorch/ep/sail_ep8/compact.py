# Transformer Engine project notice (upstream examples/pytorch/ep)
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Build unpadded, expert-major rows for the fixed BF16 EP8 transport example."""

import torch
import triton
import triton.language as tl
from transformer_engine.pytorch._mega_moe_peer import _workspace
from transformer_engine.pytorch._mega_moe_train_route import (
    _MAX_LOCAL_EXPERTS,
    TrainingRoute,
    _count_blocks,
    _gather_headers,
    _push,
    _scan_blocks,
    _scratch,
    return_grad,
    stage_source,
)

__all__ = ["prepare", "_workspace", "_scratch", "stage_source", "return_grad"]

_WORLD, _LOCAL, _TOPK = 8, 32, 8
_BLOCK = 256
_BINS = triton.next_power_of_2(_WORLD * _MAX_LOCAL_EXPERTS)
_REJECT = "The SAIL route planner rejected fixed EP8."


class UnsupportedBatch(RuntimeError):
    """All ranks can use their original dispatcher for this batch."""


@triton.jit
def _bases(reports, bases, summary, rank, E: tl.constexpr, WORLD: tl.constexpr, BINS: tl.constexpr):
    owner = tl.program_id(0)
    expert = tl.arange(0, E)
    source = tl.arange(0, WORLD)
    headers = reports + source * (BINS + 8)
    count = tl.load(headers[:, None] + owner * E + expert[None, :])
    total = tl.sum(count, 0)
    # Each expert starts immediately after its predecessor. Within an expert,
    # the original push kernel preserves source rank and then source slot order.
    begin = tl.cumsum(total) - total
    previous = tl.sum(tl.where(source[:, None] < rank, count, 0), 0)
    tl.store(bases + owner * E + expert, begin + previous)
    tl.store(summary + owner, tl.sum(total, 0))
    if owner == rank:
        invalid_id = tl.max(tl.load(headers + BINS), 0) != 0
        dropped = tl.load(headers + BINS + 1)
        tokens = tl.load(headers + BINS + 5)
        flags = tl.load(headers + BINS + 7)
        cap = tl.max(tokens, 0)
        # Keep the original planner's conservative 32-bit row limit.
        slots = tl.sum(tokens.to(tl.int64), 0) * 8
        # Check agreement about the backward collective before any peer access.
        low = tl.min(flags, 0)
        rejected = (low == 0) | (low != tl.max(flags, 0)) | (slots + E * 256 >= 2147483648)
        status = tl.where(invalid_id, 2, tl.where(cap < 2048, 3, 0))
        tl.store(summary + WORLD, tl.where(rejected, 1, status))
        tl.store(summary + WORLD + 1, cap)
        tl.store(summary + WORLD + 2, tl.load(reports + rank * (BINS + 8) + BINS + 1))
        tl.store(summary + WORLD + 3, tl.max(dropped, 0))
        tl.store(summary + WORLD + 4 + expert, total)


@triton.jit
def _unpack_compact(buf, route, prob, links, rows, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    src = buf + 2 * row.to(tl.int64)
    payload = tl.load(src + 1, row < rows, 0)
    tl.store(route + row, tl.load(src, row < rows, -1), row < rows)
    tl.store(links + row, (payload >> 32).to(tl.int32), row < rows)
    tl.store(prob + row, payload.to(tl.int32).to(tl.float32, bitcast=True), row < rows)


def prepare(x, ids, probs, experts, width, aligned, group, grad=False):
    """Publish up to eight expert IDs per token. An ID of -1 skips that slot.

    Each rank uses its current device. All ranks must participate, including
    ranks with no valid routes. At least one rank must have 2048 source tokens.
    """
    if group.size() != _WORLD:
        raise RuntimeError(_REJECT)
    rank = group.rank()
    device = torch.device("cuda", torch.cuda.current_device())
    eligible = (
        experts == _LOCAL
        and width == 512
        and aligned
        and all(isinstance(t, torch.Tensor) for t in (x, ids, probs))
        and x.device == ids.device == probs.device == device
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.size(1) == 2048
        and ids.dtype == torch.int32
        and probs.dtype == torch.float32
        and ids.shape == probs.shape == (x.size(0), _TOPK)
        and ids.is_contiguous()
        and probs.is_contiguous()
        and ids.numel() + _LOCAL * _BLOCK < 2**31
    )
    # An invalid rank contributes an ineligible header instead of exiting
    # while the other ranks wait in the collective.
    kwargs = dict(device=device, dtype=torch.int32)
    header = torch.empty(_BINS + 8, **kwargs)
    if eligible:
        tokens, slots = x.size(0), ids.numel()
        blocks = max(1, triton.cdiv(slots, _BLOCK))
        hist = torch.empty((blocks, _BINS + 2), **kwargs)
        prefix = torch.empty((blocks, _BINS), **kwargs)
        _count_blocks[(blocks,)](
            ids, hist, slots, _TOPK, *ids.stride(), _LOCAL, _WORLD, _BINS, _BLOCK
        )
        scan = blocks if blocks <= 4096 else 1
        _scan_blocks[(_BINS + 2,)](
            hist,
            prefix,
            header,
            scan,
            _LOCAL,
            2048,
            width,
            tokens,
            _TOPK,
            4 | (int(grad) << 1) | 1,  # BF16, backward participation, eligible.
            _BINS,
            triton.next_power_of_2(scan),
        )
        if blocks > scan:
            cumulative = torch.cumsum(hist, dim=0, dtype=torch.int32)
            torch.sub(cumulative[:, :_BINS], hist[:, :_BINS], out=prefix)
            header[: _BINS + 2].copy_(cumulative[-1])
    else:
        header.zero_()
    reports = _gather_headers(header, group)
    bases = torch.empty(_WORLD * _LOCAL, **kwargs)
    summary = torch.empty(_WORLD + 4 + _LOCAL, **kwargs)
    _bases[(_WORLD,)](reports, bases, summary, rank, _LOCAL, _WORLD, _BINS)
    host = summary.cpu().tolist()
    status, cap, dropped, any_dropped = host[_WORLD : _WORLD + 4]
    if status == 2:
        raise ValueError("Expected expert IDs in range or -1")
    if status == 3:
        raise UnsupportedBatch("At least one EP8 rank must have 2048 tokens")
    if status or not eligible:
        raise RuntimeError(_REJECT)

    rows = host[rank]
    counts = torch.tensor(host[_WORLD + 4 :], dtype=torch.long, device="cpu")
    state = _workspace(group)
    with state.lock:
        scratch = _scratch(group, device, max(2 * max(host[:_WORLD]), cap * _TOPK // 2))
        peers = state.buffers(group, ((1 + _TOPK) * cap, 2048), x)
        scratch.handle.barrier(channel=0)
        stage_source(peers[rank], x, cap, _TOPK, bool(dropped))
        if slots:
            _push[(blocks,)](
                ids,
                probs,
                prefix,
                bases,
                tuple(scratch.peers),
                slots,
                *ids.stride(),
                *probs.stride(),
                rank,
                _LOCAL,
                _TOPK,
                _BINS,
                _BLOCK,
                True,  # Reuse one peer read for all local experts of a token.
            )
        scratch.handle.barrier(channel=1)
        route = torch.empty(rows, device=device, dtype=torch.int64)
        packed_prob = torch.empty(rows, device=device, dtype=torch.float32)
        links = torch.empty(rows, **kwargs)
        if rows:
            _unpack_compact[(triton.cdiv(rows, _BLOCK),)](
                scratch.peers[rank], route, packed_prob, links, rows, _BLOCK
            )
        scratch.done.record(torch.cuda.current_stream(device))
    plan = TrainingRoute(group, cap, tokens, _TOPK, bool(dropped), bool(any_dropped))
    return plan, route, counts, packed_prob, peers, links
