// Transformer Engine project notice (upstream examples/pytorch/ep)
// Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.
// PPU bulk transport with the SAIL compact plan's per-owner token fanout.
#include <cuda_runtime.h>
#include <cstdint>

struct Peers { uint16_t* buffers[8]; };

template <bool Pull>
__global__ void move_rows(Peers peers, uint16_t* data, const int64_t* route,
                          const float* probs, const int* links, int rows, int rank, int cap) {
    constexpr int width = 2048, segments = width / 256;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int first_link = Pull && links ? links[row] : 0;
    if (first_link < 0) return;

    const int64_t key = route[row];
    const int owner = key >> 32;
    const unsigned slot = static_cast<unsigned>(key);
    uint16_t* packed = data + int64_t(row) * width;
    uint16_t* peer = peers.buffers[owner] + int64_t(Pull ? slot / 8 : cap + slot) * width;
    const uint16_t* source = Pull ? peer : packed;
    uint4 values[segments];
#pragma unroll
    for (int j = 0; j < segments; ++j) {
        if (Pull && owner != rank)
            values[j] = __ppu_remote_load_bulk_b32x4(source + j * 256);
        else
            values[j] = __ppu_global_ldcg_bulk_b32x4(source + j * 256);
    }
    if constexpr (Pull) {
        int target = row;
        int next = first_link;
        while (true) {
            auto* dest = data + int64_t(target) * width;
            const bool zero = probs && probs[target] == 0.0f;
#pragma unroll
            for (int j = 0; j < segments; ++j)
                __ppu_global_store_bulk_volatile_b32x4(dest + j * 256,
                                                      zero ? make_uint4(0, 0, 0, 0) : values[j]);
            if (!next) break;
            target = next - 1;
            next = ~links[target];
        }
    } else {
#pragma unroll
        for (int j = 0; j < segments; ++j) {
            if (owner == rank) __ppu_global_store_bulk_volatile_b32x4(peer + j * 256, values[j]);
            else __ppu_remote_store_bulk_volatile_b32x4(peer + j * 256, values[j]);
        }
    }
    __syncwarp();
    if ((threadIdx.x & 31) == 0) __ppu_threadfence_system_uncache();
}

extern "C" int sail_move_rows(const uint64_t* addresses, void* data, const void* route,
                              const void* probs, const void* links, int rows, int rank, int cap,
                              int pull, void* stream) {
    if (rows == 0) return 0;
    Peers peers;
    for (int r = 0; r < 8; ++r) peers.buffers[r] = reinterpret_cast<uint16_t*>(addresses[r]);
    dim3 block(256), grid((rows + 7) / 8);
    if (pull) {
        move_rows<true><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
            peers, static_cast<uint16_t*>(data), static_cast<const int64_t*>(route),
            static_cast<const float*>(probs), static_cast<const int*>(links), rows, rank, cap);
    } else {
        move_rows<false><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
            peers, static_cast<uint16_t*>(data), static_cast<const int64_t*>(route),
            nullptr, nullptr, rows, rank, cap);
    }
    return cudaPeekAtLastError();
}
