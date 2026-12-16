# Transformer Engine project notice (upstream examples/pytorch/ep)
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.
"""Check EP8 dispatch, combine and their gradients against independent torch tensors.

torchrun --standalone --nproc-per-node=8 test_transport.py /absolute/path/to/library.so
"""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist


def check_bits(name, actual, expected):
    """Compare storage bits, including the sign of zero."""
    if (actual.shape, actual.dtype, actual.device) != (
        expected.shape,
        expected.dtype,
        expected.device,
    ):
        raise AssertionError(f"{name} has the wrong shape, dtype or device")
    a = actual.detach().contiguous().view(torch.uint8)
    b = expected.contiguous().view(torch.uint8)
    if not a.numel() or not torch.equal(a, b):
        raise AssertionError(f"{name} differs on rank {dist.get_rank()}")


def slot_sum(values):
    """Accumulate in descending global expert order, rounding only once to BF16."""
    total = torch.zeros_like(values[:, 0], dtype=torch.float32)
    for slot in range(8):
        total.add_(values[:, slot].float())
    return total.bfloat16()


def check_case(t, group, device, sizes, single_owner):
    # Reconstruct the complete group on each rank. No test inputs come from the plan.
    rank = group.rank()
    offset = sum(sizes[:rank])
    local = slice(offset, offset + sizes[rank])
    n = sum(sizes)
    row = torch.arange(n)[:, None]
    slot = torch.arange(8)[None, :]
    owner = row % 8 if single_owner else (row + slot // 2) % 8
    ids = (32 * owner + (5 * row + slot) % 32).sort(descending=True).values
    counts = torch.bincount(ids.flatten(), minlength=256).view(8, 32)[rank]
    # Stable expert-major packing preserves source rank and source token order.
    src, pos = torch.where(ids // 32 == rank)
    order = ids[src, pos].argsort(stable=True)
    src, pos = src[order].to(device), pos[order].to(device)

    weights = ((row * 17 + slot * 29) % 7919 + 1).float()
    weights[::2, 6] = 0.0
    weights[1::2, 7] = -0.0
    weights /= weights.sum(dim=1, keepdim=True)
    mask = torch.zeros((sizes[rank], 256), dtype=torch.bool).scatter_(1, ids[local], True)
    scores = torch.zeros_like(mask, dtype=torch.float32).scatter_(1, ids[local], weights[local])
    # A unique upstream gradient for every selected route, including zero weights.
    dp = torch.arange(1, 8 * n + 1, dtype=torch.float32).view(n, 8)
    ds = torch.zeros_like(scores).scatter_(1, ids[local], dp[local])
    scores = scores.to(device).requires_grad_()
    expected_pp = weights.to(device)[src, pos]

    gen = torch.Generator(device=device).manual_seed(42)

    def sample(*shape):
        return torch.randn(*shape, 2048, dtype=torch.bfloat16, device=device, generator=gen)

    inputs, dy = sample(n), sample(n)
    outputs, gradients = sample(n, 8), sample(n, 8)
    # The first column distinguishes reversed slot order. The second detects BF16 sums.
    for values in (outputs, gradients):
        values[:, :, :2] = 0
        values[:, :3, :2] = values.new_tensor([[2**24, 256], [1, 1], [-(2**24), -256]])
    # Selected padding retains its slot. Only the packed activation is cleared.
    outputs.masked_fill_((weights.to(device) == 0).unsqueeze(-1), 0)
    dpp = dp.to(device)[src, pos]

    x = inputs[local].clone().requires_grad_()
    packed, pp, actual_counts, plan = t.dispatch(x, scores, mask.to(device), group)
    y = outputs[src, pos].requires_grad_()
    combined = t.combine(y, plan)
    (dy_owner,) = torch.autograd.grad(combined, y, dy[local].clone())
    dx, dprobs = torch.autograd.grad((packed, pp), (x, scores), (gradients[src, pos], dpp))

    check_bits("counts", actual_counts, counts)
    check_bits("packed", packed, inputs[src].masked_fill((expected_pp == 0)[:, None], 0))
    check_bits("probabilities", pp, expected_pp)
    check_bits("combine", combined, slot_sum(outputs[local]))
    check_bits("combine backward", dy_owner, dy[src])
    check_bits("dispatch backward", dx, slot_sum(gradients[local]))
    check_bits("score backward", dprobs, ds.to(device))
    dist.barrier(group)
    if rank == 0:
        print(f"PASS on all ranks, bitwise match for all seven checks, sizes={sizes}", flush=True)


def check_score_grad(t, device):
    # Include both signs of zero and the two smallest signed subnormal values.
    bits = torch.tensor(
        [0, -2147483648, 1, -2147483647, 0x7F7FFFFF, -8388609, 1 << 30, -1 << 30],
        dtype=torch.int32,
        device=device,
    )
    for n in (1, 17, 2048, 8192):
        scores = torch.ones((n, 256), dtype=torch.float32, device=device, requires_grad=True)
        ids = torch.arange(8, device=device).flip(0).expand(n, -1)
        slots = bits.view(torch.float32).expand(n, -1)
        (expected,) = torch.autograd.grad(scores.gather(1, ids), scores, slots)
        check_bits("score VJP", t._score_grad(ids, slots), expected)
    if t._score_grad(ids[:0], slots[:0]).shape != (0, 256):
        raise AssertionError("Incorrect empty score gradient")


def check_rejections(t, group, device):
    """A defect on one rank must not leave the other seven in a peer barrier."""
    x = torch.ones((2048, 2048), device=device, dtype=torch.bfloat16, requires_grad=True)
    scores = torch.ones((2048, 256), device=device, dtype=torch.float32)
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[:, ::32] = True
    bad = group.rank() == 3

    def rejected(exception, fn, *args):
        try:
            fn(*args)
        except exception:
            dist.barrier(group)
            return
        raise AssertionError(f"Expected all ranks to raise {exception.__name__}")

    rejected(t.UnsupportedBatch, t.dispatch, x[:-1], scores[:-1], mask[:-1], group)
    with torch.set_grad_enabled(not bad):
        rejected(RuntimeError, t.dispatch, x, scores, mask, group)
    rejected(RuntimeError, t.dispatch, x.float() if bad else x, scores, mask, group)
    if bad:
        mask[0, 1] = True
    rejected(ValueError, t.dispatch, x, scores, mask, group)
    mask[0, 1] = False
    packed, _, _, plan = t.dispatch(x, scores, mask, group)
    rejected(ValueError, t.combine, packed.float() if bad else packed, plan)
    rejected(ValueError, t.combine, packed.detach() if bad else packed, plan)
    if group.rank() == 0:
        print("PASS collective rejections on all ranks, six cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    library = parser.parse_args().library
    if not library.is_absolute() or not library.is_file() or library.suffix != ".so":
        parser.error("Supply an absolute path to the compiled .so file")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True, warn_only=False)
    dist.init_process_group("nccl")
    try:
        import transport as t

        group = dist.group.WORLD
        if group.size() != 8 or group.rank() != device.index:
            raise RuntimeError("Run on one node with eight local ranks")
        supported = t.initialize(group, device, str(library))
        ready = torch.tensor([int(supported is True)], device=device, dtype=torch.int32)
        dist.all_reduce(ready, op=dist.ReduceOp.MIN)
        if not ready.item():
            raise RuntimeError("Unsupported EP8 transport on one or more ranks")
        check_case(t, group, device, [2049] * 8, single_owner=True)
        check_case(t, group, device, [17, 65, 257, 513, 1025, 1537, 2047, 2048], single_owner=False)
        check_score_grad(t, device)
        check_rejections(t, group, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
