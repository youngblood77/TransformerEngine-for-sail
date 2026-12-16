// Transformer Engine project notice (upstream examples/pytorch/ep)
// Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.
// Ordered FP32 slot reduction. Round once after all eight contributions.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kTopK = 8;
constexpr int kHidden = 2048;
constexpr int kVector = 4;
constexpr int kColumns = kHidden / kVector;

struct alignas(8) Bf16x4 {
    __nv_bfloat16 lanes[kVector];
};

__global__ __launch_bounds__(128) void reduce_slots(
    const Bf16x4* slots, Bf16x4* output, int64_t tokens) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < tokens * kColumns; index += stride) {
        const int64_t first = (index / kColumns) * kTopK * kColumns + index % kColumns;
        float sum[kVector] = {};
        #pragma unroll
        for (int slot = 0; slot < kTopK; ++slot) {
            const auto values = slots[first + int64_t(slot) * kColumns];
            #pragma unroll
            for (int lane = 0; lane < kVector; ++lane)
                sum[lane] += __bfloat162float(values.lanes[lane]);
        }
        Bf16x4 result;
        #pragma unroll
        for (int lane = 0; lane < kVector; ++lane)
            result.lanes[lane] = __float2bfloat16_rn(sum[lane]);
        output[index] = result;
    }
}

}  // namespace

extern "C" int sail_combine_bf16(const void* slots, void* output, int64_t tokens, void* stream) {
    if (tokens == 0) return 0;
    if ((reinterpret_cast<uintptr_t>(slots) | reinterpret_cast<uintptr_t>(output)) & 7)
        return cudaErrorInvalidValue;
    constexpr int threads = 128;
    const auto blocks = (tokens * kColumns + threads - 1) / threads;
    reduce_slots<<<blocks < 65535 ? blocks : 65535, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Bf16x4*>(slots), static_cast<Bf16x4*>(output), tokens);
    return cudaGetLastError();
}
