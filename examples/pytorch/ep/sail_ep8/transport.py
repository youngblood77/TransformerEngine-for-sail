# Transformer Engine project notice (upstream examples/pytorch/ep)
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Opt-in compact BF16 dispatch and combine for one eight-device SAIL peer group."""

import ctypes
import hashlib
from pathlib import Path
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from compact import (
    UnsupportedBatch as UnsupportedBatch,
)
from compact import (
    _workspace,
    prepare,
    return_grad,
    stage_source,
)
from transformer_engine.pytorch._mega_moe_peer import _peer_supported

_libraries = WeakKeyDictionary()
DevicePointers = ctypes.c_uint64 * 8


def initialize(group, device, library):
    """Collectively select the peer path. Keep using the caller's dispatcher on False."""
    if group.size() != 8 or not _peer_supported(group, device):
        return False
    try:
        path = Path(library).resolve(strict=True)
        digest = hashlib.sha256(path.read_bytes()).digest()
        lib = ctypes.CDLL(str(path))
        lib.sail_move_rows.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            *([ctypes.c_void_p] * 4),
            *([ctypes.c_int] * 4),
            ctypes.c_void_p,
        ]
        lib.sail_combine_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
    except (OSError, AttributeError):
        digest = None
    digests = [None] * 8
    dist.all_gather_object(digests, digest, group=group)
    if digest is None or len(set(digests)) != 1:
        return False
    _libraries[group] = lib
    return True


def slot_sum(slots, group):
    out = slots.new_empty((slots.size(0), 2048))
    status = _libraries[group].sail_combine_bf16(
        slots.data_ptr(),
        out.data_ptr(),
        slots.size(0),
        torch.cuda.current_stream(slots.device).cuda_stream,
    )
    if status:
        raise RuntimeError(f"SAIL slot reduction failed with status {status}")
    return out


def transfer(data, route, peers, plan, pull, probs=None, links=None):
    result = _libraries[plan.group].sail_move_rows(
        DevicePointers(*(t.data_ptr() for t in peers)),
        data.data_ptr(),
        route.data_ptr(),
        probs.data_ptr() if probs is not None else None,
        links.data_ptr() if links is not None else None,
        route.numel(),
        plan.group.rank(),
        plan.cap,
        int(pull),
        torch.cuda.current_stream(data.device).cuda_stream,
    )
    if result:
        raise RuntimeError(f"SAIL peer transport kernel failed to launch, CUDA status {result}.")


def owner_to_source(data, route, plan):
    state = _workspace(plan.group)
    with state.lock:
        peers = state.buffers(plan.group, ((1 + plan.topk) * plan.cap, data.shape[1]), data)
        state.handle.barrier(channel=0)
        local = peers[plan.group.rank()]
        slots = local[plan.cap : plan.cap + plan.tokens * plan.topk].view(
            plan.tokens, plan.topk, data.shape[1]
        )
        if plan.any_dropped:
            if plan.dropped:
                slots.zero_()
            state.handle.barrier(channel=1)
        transfer(data, route, peers, plan, False)
        state.handle.barrier(channel=2)
        result = slot_sum(slots, plan.group)
        state.done.record(torch.cuda.current_stream(data.device))
    return result


@triton.jit
def _write_scores(ids, slots, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = i < n
    expert = tl.load(ids + i, active, 0)
    bits = tl.load(slots + i, active, 0.0).to(tl.int32, bitcast=True)
    # Gather backward adds to a fresh +0. Map either sign of zero to +0.
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    dest = (i // 8).to(tl.int64) * 256 + expert
    tl.store(out + dest, bits.to(tl.float32, bitcast=True), active)


def _score_grad(ids, slots):
    # topk returns distinct indices per token. TE zeros the dropped slots.
    out = slots.new_zeros((ids.size(0), 256))
    n = slots.numel()
    if n:
        _write_scores[(triton.cdiv(n, 256),)](ids.contiguous(), slots.contiguous(), out, n, 256)
    return out


class Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scores, packed, packed_prob, route, plan, ids):
        ctx.save_for_backward(route, ids)
        ctx.plan = plan
        return packed, packed_prob

    @staticmethod
    def backward(ctx, dx, dp):
        route, ids = ctx.saved_tensors
        plan = ctx.plan
        dx = owner_to_source(dx.contiguous(), route, plan)
        # Every rank must return its peers' gradients, even if its own router is frozen.
        slots = return_grad(dp.contiguous(), route, plan)
        ds = _score_grad(ids, slots) if ctx.needs_input_grad[1] else None
        return dx, ds, None, None, None, None, None


class Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, route, plan, links):
        ctx.save_for_backward(route, links)
        ctx.plan = plan
        return owner_to_source(x.contiguous(), route, plan)

    @staticmethod
    def backward(ctx, dy):
        route, links = ctx.saved_tensors
        plan = ctx.plan
        grad = torch.empty((route.numel(), dy.shape[1]), dtype=dy.dtype, device=dy.device)
        state = _workspace(plan.group)
        with state.lock:
            peers = state.buffers(plan.group, ((1 + plan.topk) * plan.cap, dy.shape[1]), dy)
            state.handle.barrier(channel=0)
            stage_source(peers[plan.group.rank()], dy, plan.cap, plan.topk, False)
            state.handle.barrier(channel=1)
            transfer(grad, route, peers, plan, True, links=links)
            state.done.record(torch.cuda.current_stream(dy.device))
        return grad, None, None, None


def select_ids(mask):
    # TE sums expert contributions in descending global expert order.
    return (
        mask.to(torch.int32)
        .topk(8, dim=-1, sorted=False)
        .indices.sort(dim=-1, descending=True)
        .values
    )


def prepare_dispatch(x, scores, mask, group):
    ids = select_ids(mask)
    probabilities = scores.detach().gather(-1, ids).contiguous()
    route_ids = ids.to(torch.int32).masked_fill(~mask.gather(-1, ids), -1)
    # Propagate an overfull mask through the shared invalid-ID check.
    route_ids.masked_fill_((mask.sum(-1, dtype=torch.int32) > 8)[:, None], 256)
    state = _workspace(group)
    grad = torch.is_grad_enabled() and (x.requires_grad or scores.requires_grad)
    with torch.no_grad(), state.lock:
        plan, route, counts, local_prob, peers, links = prepare(
            x, route_ids, probabilities, 32, 512, True, group, grad
        )
        packed = torch.empty((route.numel(), x.shape[1]), dtype=x.dtype, device=x.device)
        transfer(packed, route, peers, plan, True, local_prob, links)
        state.done.record(torch.cuda.current_stream(x.device))
    return probabilities, plan, route, counts, local_prob, packed, links, ids


def dispatch(x, scores, mask, group):
    """Pack [T,2048] BF16 inputs by expert. Return inputs, weights, CPU counts and a per-call plan.

    All ranks supply FP32 scores and a bool routing mask [T,256]. Select up to
    eight experts per token. As in TE fused permutation, a selected zero weight
    denotes padding. Keep the plan until the corresponding combine call.
    Catch UnsupportedBatch on all ranks to run the caller's original dispatcher.
    """
    if group not in _libraries:
        raise RuntimeError("Call initialize on every EP rank before dispatch")
    if (
        x.ndim != 2
        or scores.shape != mask.shape
        or mask.shape != (len(x), 256)
        or scores.dtype != torch.float32
        or mask.dtype != torch.bool
        or not (x.device == scores.device == mask.device)
    ):
        # Make peers reject this call via the same metadata collective.
        prepare(x, None, None, 32, 512, False, group)
        raise ValueError("Invalid EP8 inputs")
    _, plan, route, counts, pp, packed, links, ids = prepare_dispatch(x, scores, mask, group)
    packed, pp = Dispatch.apply(x, scores, packed, pp, route, plan, ids)
    return packed, pp, counts, (route, plan, links)


def combine(expert_output, context):
    """Return already-weighted expert rows to source ranks and sum in FP32."""
    route, plan, links = context
    valid = (
        isinstance(expert_output, torch.Tensor)
        and expert_output.layout == torch.strided
        and expert_output.dtype == torch.bfloat16
        and expert_output.device == route.device
        and expert_output.shape == (route.numel(), 2048)
        and torch.cuda.current_device() == route.device.index
    )
    grad = valid and torch.is_grad_enabled() and expert_output.requires_grad
    # A local exception here could strand peers in the slot-buffer barrier.
    modes = torch.tensor([valid and not grad, grad], dtype=torch.int32, device=route.device)
    dist.all_reduce(modes, op=dist.ReduceOp.MIN, group=plan.group)
    if not any(modes.tolist()):
        raise ValueError("EP8 requires valid BF16 expert rows and a common backward mode")
    return Combine.apply(expert_output, route, plan, links)
