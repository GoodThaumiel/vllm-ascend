// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t WIDTH = 256;
constexpr uint32_t TILE_ROWS = 64;
constexpr uint32_t ELEMENTS = WIDTH * TILE_ROWS;
constexpr uint32_t VEC_FLOATS = 64;
constexpr uint32_t BLOCK_FLOATS = 8;
constexpr uint32_t ROW_BLOCKS = WIDTH / BLOCK_FLOATS;

template <HardEvent event>
__aicore__ inline void Sync()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}
} // namespace

extern "C" __global__ __aicore__ void prefill_310p_q_norm(
    GM_ADDR x, GM_ADDR inv, GM_ADDR weight, GM_ADDR out, uint32_t rows, float eps, uint32_t computeInverse)
{
    GlobalTensor<half> xGm, gammaGm, outGm;
    GlobalTensor<float> invGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), rows * WIDTH);
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), WIDTH);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out), rows * WIDTH);
    invGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inv), rows);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ioBuf, xBuf, invBuf, scaleBuf, gammaBuf, squareBuf, sumsBuf;
    pipe.InitBuffer(ioBuf, ELEMENTS * sizeof(half));
    pipe.InitBuffer(xBuf, ELEMENTS * sizeof(float));
    pipe.InitBuffer(invBuf, TILE_ROWS * sizeof(float));
    pipe.InitBuffer(scaleBuf, TILE_ROWS * BLOCK_FLOATS * sizeof(float));
    pipe.InitBuffer(gammaBuf, WIDTH * sizeof(float));
    if (computeInverse) {
        pipe.InitBuffer(squareBuf, ELEMENTS * sizeof(float));
        pipe.InitBuffer(sumsBuf, (WIDTH / VEC_FLOATS) * TILE_ROWS * sizeof(float));
    }
    auto io = ioBuf.Get<half>();
    auto xf = xBuf.Get<float>();
    auto inverse = invBuf.Get<float>();
    auto scales = scaleBuf.Get<float>();
    auto gamma = gammaBuf.Get<float>();

    DataCopy(io, gammaGm, WIDTH);
    Sync<HardEvent::MTE2_V>();
    Cast(gamma, io, RoundMode::CAST_NONE, WIDTH);
    Sync<HardEvent::V_MTE2>();

    const uint32_t tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    const BinaryRepeatParams scaleStride{1, 1, 0, ROW_BLOCKS, ROW_BLOCKS, 1};
    const BinaryRepeatParams gammaStride{1, 1, 1, ROW_BLOCKS, ROW_BLOCKS, 0};
    const BinaryRepeatParams rowStride{1, 1, 1, ROW_BLOCKS, ROW_BLOCKS, ROW_BLOCKS};
    for (uint32_t tile = tiles * core / cores; tile < tiles * (core + 1) / cores; ++tile) {
        const uint32_t first = TILE_ROWS * tile;
        const uint32_t count = rows - first < TILE_ROWS ? rows - first : TILE_ROWS;
        DataCopy(io, xGm[first * WIDTH], count * WIDTH);
        if (!computeInverse) {
            DataCopy(inverse, invGm[first], count);
        }
        Sync<HardEvent::MTE2_V>();
        Cast(xf, io, RoundMode::CAST_NONE, count * WIDTH);
        if (computeInverse) {
            auto squares = squareBuf.Get<float>();
            auto sums = sumsBuf.Get<float>();
            PipeBarrier<PIPE_V>();
            Mul(squares, xf, xf, count * WIDTH);
            PipeBarrier<PIPE_V>();
            if (computeInverse == 3) {
                // Match the native D256 reduction order: combine the four
                // 64-wide stripes in pairs across the two halves first.
                Add(squares, squares, squares[2 * VEC_FLOATS], VEC_FLOATS, count, rowStride);
                Add(squares[VEC_FLOATS], squares[VEC_FLOATS], squares[3 * VEC_FLOATS],
                    VEC_FLOATS, count, rowStride);
                PipeBarrier<PIPE_V>();
                Add(squares, squares, squares[VEC_FLOATS], VEC_FLOATS, count, rowStride);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(sums, squares, VEC_FLOATS, count, 1, 1, ROW_BLOCKS);
            } else {
                for (uint32_t col = 0; col < WIDTH; col += VEC_FLOATS) {
                    WholeReduceSum(sums[(col / VEC_FLOATS) * TILE_ROWS], squares[col],
                                   VEC_FLOATS, count, 1, 1, ROW_BLOCKS);
                }
                PipeBarrier<PIPE_V>();
                Add(sums, sums, sums[TILE_ROWS], count);
                Add(sums[2 * TILE_ROWS], sums[2 * TILE_ROWS], sums[3 * TILE_ROWS], count);
                PipeBarrier<PIPE_V>();
                Add(sums, sums, sums[2 * TILE_ROWS], count);
            }
            PipeBarrier<PIPE_V>();
            Muls(sums, sums, 1.0f / WIDTH, count);
            PipeBarrier<PIPE_V>();
            Adds(sums, sums, eps, count);
            PipeBarrier<PIPE_V>();
            auto correction = sums[TILE_ROWS];
            if (computeInverse >= 2) {
                Sqrt(sums, sums, count);
                Duplicate(correction, 1.0f, count);
                PipeBarrier<PIPE_V>();
                Div(inverse, correction, sums, count);
                PipeBarrier<PIPE_V>();
            } else {
                Rsqrt(inverse, sums, count);
                PipeBarrier<PIPE_V>();
                for (uint32_t step = 0; step < 2; ++step) {
                    Mul(correction, sums, inverse, count);
                    PipeBarrier<PIPE_V>();
                    Mul(correction, correction, inverse, count);
                    PipeBarrier<PIPE_V>();
                    Muls(correction, correction, -0.5f, count);
                    PipeBarrier<PIPE_V>();
                    Adds(correction, correction, 1.5f, count);
                    PipeBarrier<PIPE_V>();
                    Mul(inverse, inverse, correction, count);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        Brcb(scales, inverse, count / BLOCK_FLOATS, {1, BLOCK_FLOATS});
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < WIDTH; col += VEC_FLOATS) {
            Mul(xf[col], xf[col], scales, VEC_FLOATS, count, scaleStride);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < WIDTH; col += VEC_FLOATS) {
            Mul(xf[col], xf[col], gamma[col], VEC_FLOATS, count, gammaStride);
        }
        PipeBarrier<PIPE_V>();
        Cast(io, xf, RoundMode::CAST_NONE, count * WIDTH);
        Sync<HardEvent::V_MTE3>();
        DataCopy(outGm[first * WIDTH], io, count * WIDTH);
        if (computeInverse) {
            DataCopy(invGm[first], inverse, count);
        }
        Sync<HardEvent::MTE3_MTE2>();
    }
}
