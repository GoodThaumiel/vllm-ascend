// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "hidden_norm_layout.h"

using namespace AscendC;

namespace {
using namespace hidden_norm;

template <HardEvent event>
__aicore__ inline void Sync()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <bool WITH_RESIDUAL>
__aicore__ inline void CopyInput(const LocalTensor<half>& x, const LocalTensor<half>& residual,
                                const GlobalTensor<half>& xGm, const GlobalTensor<half>& residualGm,
                                uint32_t first, uint32_t elements)
{
    DataCopy(x, xGm[first], elements);
    if constexpr (WITH_RESIDUAL) {
        DataCopy(residual, residualGm[first], elements);
    }
}

template <uint32_t TILE_ROWS, bool WITH_RESIDUAL = false, bool PREFETCH = false>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR inverse,
                           uint32_t rows, float eps, bool fold, GM_ADDR residual, GM_ADDR sumOut)
{
    GlobalTensor<half> xGm, gammaGm, yGm;
    GlobalTensor<float> inverseGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), rows * WIDTH);
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gamma), WIDTH);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), rows * WIDTH);
    inverseGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inverse), (rows + 7) & ~7u);

    GlobalTensor<half> residualGm, sumGm;
    if constexpr (WITH_RESIDUAL) {
        residualGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residual), rows * WIDTH);
        sumGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sumOut), rows * WIDTH);
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> ioBuf, valueBuf, squareBuf, gammaBuf, firstBuf, secondBuf, scalarBuf, scaleBuf;
    pipe.InitBuffer(ioBuf, TILE_ROWS * WIDTH * sizeof(half));
    pipe.InitBuffer(valueBuf, TILE_ROWS * WIDTH * sizeof(float));
    pipe.InitBuffer(gammaBuf, WIDTH * sizeof(float));
    pipe.InitBuffer(firstBuf, TILE_ROWS * FIRST_PARTIALS * sizeof(float));
    pipe.InitBuffer(secondBuf, TILE_ROWS * SECOND_PARTIALS * sizeof(float));
    pipe.InitBuffer(scalarBuf, (PREFETCH ? 4 : 3) * TILE_ROWS * sizeof(float));
    pipe.InitBuffer(scaleBuf, TILE_ROWS * BLOCK_FLOATS * sizeof(float));
    if constexpr (TILE_ROWS == 8) {
        pipe.InitBuffer(squareBuf, TILE_ROWS * WIDTH * sizeof(float));
    }
    TBuf<TPosition::VECCALC> residualBuf, nextIoBuf;
    LocalTensor<half> r;
    if constexpr (WITH_RESIDUAL) {
        pipe.InitBuffer(residualBuf, TILE_ROWS * WIDTH * sizeof(half));
        r = residualBuf.Get<half>();
    }
    auto io = ioBuf.Get<half>();
    auto nextIo = io;
    if constexpr (PREFETCH) {
        pipe.InitBuffer(nextIoBuf, TILE_ROWS * WIDTH * sizeof(half));
        nextIo = nextIoBuf.Get<half>();
    }
    auto values = valueBuf.Get<float>();
    auto squares = values;
    if constexpr (TILE_ROWS == 8) {
        squares = squareBuf.Get<float>();
    }
    auto weights = gammaBuf.Get<float>();
    auto first = firstBuf.Get<float>();
    auto second = secondBuf.Get<float>();
    auto inv = scalarBuf.Get<float>();
    auto sum = inv[TILE_ROWS];
    auto ones = inv[2 * TILE_ROWS];
    auto nextInv = PREFETCH ? inv[3 * TILE_ROWS] : inv;
    auto scale = scaleBuf.Get<float>();

    DataCopy(io, gammaGm, WIDTH);
    Sync<HardEvent::MTE2_V>();
    Cast(weights, io, RoundMode::CAST_NONE, WIDTH);
    Duplicate(ones, 1.0f, TILE_ROWS);
    Sync<HardEvent::V_MTE2>();

    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    const uint32_t tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    const uint32_t firstTile = tiles * core / cores;
    const uint32_t lastTile = tiles * (core + 1) / cores;
    const BinaryRepeatParams inverseStride{1, 1, 0, 8, 8, 0};
    if constexpr (PREFETCH) {
        if (firstTile < lastTile) {
            const uint32_t start = firstTile * TILE_ROWS;
            const uint32_t count = rows - start < TILE_ROWS ? rows - start : TILE_ROWS;
            CopyInput<WITH_RESIDUAL>(io, r, xGm, residualGm, start * WIDTH, count * WIDTH);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
    }
    for (uint32_t tile = firstTile; tile < lastTile; ++tile) {
        const uint32_t start = tile * TILE_ROWS;
        const uint32_t count = rows - start < TILE_ROWS ? rows - start : TILE_ROWS;
        const uint32_t n = count * WIDTH;
        const uint32_t alignedCount = (count + 7) & ~7u;

        if constexpr (PREFETCH) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            CopyInput<WITH_RESIDUAL>(io, r, xGm, residualGm, start * WIDTH, n);
            Sync<HardEvent::MTE2_V>();
        }
        if constexpr (WITH_RESIDUAL) {
            // Gemma consumes the rounded FP16 sum in the norm as well as the residual path.
            Add(io, io, r, n);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (PREFETCH) {
            if (tile + 1 < lastTile) {
                // The residual buffer is shared. The current Add must finish before reuse.
                if constexpr (WITH_RESIDUAL) {
                    Sync<HardEvent::V_MTE2>();
                }
                const uint32_t nextStart = start + TILE_ROWS;
                const uint32_t nextCount = rows - nextStart < TILE_ROWS ? rows - nextStart : TILE_ROWS;
                CopyInput<WITH_RESIDUAL>(nextIo, r, xGm, residualGm, nextStart * WIDTH, nextCount * WIDTH);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
        }
        if constexpr (WITH_RESIDUAL) {
            Sync<HardEvent::V_MTE3>();
            DataCopy(sumGm[start * WIDTH], io, n);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        Cast(values, io, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Mul(squares, values, values, n);
        PipeBarrier<PIPE_V>();

        if (fold) {
            // The native wide-row kernel sums opposite halves before reducing a vector repeat.
            // Pack the last fold densely so the final reduction covers all rows in one instruction.
            for (uint32_t width = WIDTH / 2; width > VEC_FLOATS; width /= 2) {
                for (uint32_t row = 0; row < count; ++row) {
                    auto stripe = squares[row * WIDTH];
                    Add(stripe, stripe, stripe[width], width);
                }
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t row = 0; row < count; ++row) {
                auto stripe = squares[row * WIDTH];
                Add(first[row * VEC_FLOATS], stripe, stripe[VEC_FLOATS], VEC_FLOATS);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(sum, first, VEC_FLOATS, count, 1, 1, VEC_FLOATS / BLOCK_FLOATS);
        } else {
            // Each repeat emits eight FP32 partial sums from a contiguous 64-value stripe.
            // Keep the repeat count representable without requiring a row stride of 256 blocks.
            const uint32_t repeats = n / VEC_FLOATS;
            for (uint32_t rep = 0; rep < repeats; rep += 128) {
                const uint32_t batch = repeats - rep < 128 ? repeats - rep : 128;
                BlockReduceSum(first[rep * BLOCK_FLOATS], squares[rep * VEC_FLOATS], batch, VEC_FLOATS, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            BlockReduceSum(second, first, count * (FIRST_PARTIALS / VEC_FLOATS), VEC_FLOATS, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(sum, second, SECOND_PARTIALS, count, 1, 1, SECOND_PARTIALS / BLOCK_FLOATS);
        }
        PipeBarrier<PIPE_V>();

        if constexpr (TILE_ROWS == 16) {
            // Retain the half input instead of reserving a second full FP32 tile.
            Cast(values, io, RoundMode::CAST_NONE, n);
        }
        Muls(sum, sum, 1.0f / WIDTH, count);
        PipeBarrier<PIPE_V>();
        Adds(sum, sum, eps, count);
        PipeBarrier<PIPE_V>();
        Sqrt(sum, sum, count);
        if (count != alignedCount) {
            Duplicate(inv, 0.0f, alignedCount);
        }
        PipeBarrier<PIPE_V>();
        Div(inv, ones, sum, count);
        PipeBarrier<PIPE_V>();
        Brcb(scale, inv, alignedCount / BLOCK_FLOATS, {1, BLOCK_FLOATS});
        PipeBarrier<PIPE_V>();

        for (uint32_t row = 0; row < count; ++row) {
            auto dst = values[row * WIDTH];
            Mul(dst, dst, scale[row * BLOCK_FLOATS], VEC_FLOATS, WIDTH / VEC_FLOATS, inverseStride);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < count; ++row) {
            auto dst = values[row * WIDTH];
            Mul(dst, dst, weights, WIDTH);
        }
        PipeBarrier<PIPE_V>();
        if constexpr (WITH_RESIDUAL) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        Cast(io, values, RoundMode::CAST_NONE, n);
        Sync<HardEvent::V_MTE3>();
        DataCopy(yGm[start * WIDTH], io, n);
        DataCopy(inverseGm[start], inv, alignedCount);
        // The next tile can reach V before these stores finish. Both io and
        // inverse alternate slots. MTE2 gates their reuse two tiles later.
        Sync<HardEvent::MTE3_MTE2>();
        if constexpr (PREFETCH) {
            auto previous = io;
            io = nextIo;
            nextIo = previous;
            auto previousInv = inv;
            inv = nextInv;
            nextInv = previousInv;
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void prefill_310p_hidden_norm(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR inverse, uint32_t rows, float eps, uint32_t tileRows, uint32_t fold, uint32_t prefetch)
{
    if (tileRows == 8) {
        if (prefetch) {
            Run<8, false, true>(x, gamma, y, inverse, rows, eps, fold, nullptr, nullptr);
        } else {
            Run<8>(x, gamma, y, inverse, rows, eps, fold, nullptr, nullptr);
        }
    } else {
        Run<16>(x, gamma, y, inverse, rows, eps, fold, nullptr, nullptr);
    }
}

extern "C" __global__ __aicore__ void prefill_310p_hidden_norm_residual(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR inverse, GM_ADDR residual, GM_ADDR sumOut,
    uint32_t rows, float eps, uint32_t fold, uint32_t prefetch)
{
    if (prefetch) {
        Run<8, true, true>(x, gamma, y, inverse, rows, eps, fold, residual, sumOut);
    } else {
        Run<8, true>(x, gamma, y, inverse, rows, eps, fold, residual, sumOut);
    }
}
