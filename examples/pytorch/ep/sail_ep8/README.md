# Compact BF16 transport on one SAIL EP8 group

This opt-in example shows how to keep an existing grouped expert MLP while
replacing token dispatch, combine and their vector-Jacobian products. It adds
no public TE API, default dispatcher or environment variable. Use the original
dispatcher in applications outside the tested contract.

## Build and test

Use TransformerEngine-for-sail v2.21 at
`52a36eb7919bf96ca50df86a52a50aee7945dee5` with the matching PPU PyTorch,
Triton and symmetric memory implementation. The example imports private route
and workspace helpers from that revision. Building requires the PPU SDK's
`nvcc` and its bulk peer intrinsics. Each process must see all eight devices
and set its own current device. Run from this directory on an idle ZW-M890P
node with a fully connected peer fabric.

```bash
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fPIC -shared \
  -o libsail_ep8.so transport.cu combine.cu
torchrun --standalone --nproc-per-node=8 test_transport.py "$PWD/libsail_ep8.so"
```

Expect two bitwise passes and a collective rejection pass. The test uses an
independent Torch reference for counts, packed activations and scores, combined
output and all three input gradients. It includes cancellation, unequal input
lengths, selected zero scores and malformed calls. It needs no training framework,
model weights or dataset.

## Caller contract

* Use a single local NCCL group of eight ranks and a common current stream per
  rank. Use dense, aligned BF16 rows of width 2048. The boolean mask and FP32
  scores have shape `[tokens, 256]`. Select at most eight experts per token.
  Each rank owns a contiguous range of 32 experts. Each expert receives rows
  ordered by source rank and then input token. Counts are CPU int64 tensors.
* The example treats selected zero weights, including negative zero, as
  padding. Dispatch clears their packed activations. An expert must apply its
  weight exactly once and return one BF16 row per input. This convention does
  not implement a general differentiable zero-weight expert. Dropped slots
  contribute zero. Combine accumulates by descending global expert ID in FP32
  and rounds once to BF16. Dispatch backward uses the same summation order.
  Each selected expert occurs once per input row. The score gradient therefore
  has a unique writer for each selected position. The kernel writes the returned
  slot gradient directly into a zero-initialized FP32 tensor and maps either
  sign of zero to positive zero to match gather backward.
* All ranks must participate in the same order, including ranks that receive no
  rows. Preserve the autograd connection through empty expert outputs. Run
  backward through the same outputs on every rank. The route header checks
  dispatch backward participation. A separate collective checks expert output
  metadata and combine backward participation before the peer barrier. These
  checks cannot detect skipped calls or future graph divergence.
* Import only on the matching SAIL stack. Call `initialize` once on every rank
  with a trusted library before training. Keep the result for that group.
  A failed peer check or missing or inconsistent library returns `False`.
  An unsupported short batch raises `UnsupportedBatch` collectively before
  publishing peer rows. Keep the native dispatcher for these cases. Treat
  other validation and execution errors as failures.

```python
import transport

ready = transport.initialize(ep_group, device, absolute_library_path)


def run_experts(x, scores, mask, experts, native):
    if not ready:
        return native(x, scores, mask)
    try:
        packed, weights, counts, context = transport.dispatch(x, scores, mask, ep_group)
    except transport.UnsupportedBatch:  # max local token count below 2048
        return native(x, scores, mask)
    weighted = experts(packed, counts, weights)
    return transport.combine(weighted, context)
```

The caller provides both functions in this example. Use the original path for
evaluation and other layouts. The example assumes a synchronous, single-host
training loop. Cross-host groups, concurrent use of the peer workspace, graph
capture, higher-order gradients, capacity padding and low-precision recipes
are outside the tested scope.
