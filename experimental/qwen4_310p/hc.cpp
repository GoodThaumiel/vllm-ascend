// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t H = 2048;
constexpr uint32_t C = 4;
constexpr uint32_t D = C * H;

template <HardEvent E>
__aicore__ inline void Sync()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

// Split the hidden dimension at small T. Each core owns all four
// stream contributions for a contiguous stripe of the final vector.
template <uint32_t W>
__aicore__ inline void Mix(GM_ADDR x, GM_ADDR gate, GM_ADDR out, uint32_t rows)
{
    constexpr uint32_t N = C * W;
    GlobalTensor<half> xGm, gGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), rows * D);
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate), rows * D);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out), rows * H);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ioBuf, valueBuf, gateBuf;
    pipe.InitBuffer(ioBuf, (4 * N + W) * sizeof(half));
    pipe.InitBuffer(valueBuf, N * sizeof(float));
    pipe.InitBuffer(gateBuf, N * sizeof(float));
    auto io = ioBuf.Get<half>();
    auto value = valueBuf.Get<float>();
    auto denom = gateBuf.Get<float>();
    const DataCopyParams stripes{C, W / 16, (H - W) / 16, 0};
    const uint32_t tasks = rows * (H / W);
    const uint32_t step = GetBlockNum();
    const uint32_t first = GetBlockIdx();
    if (first >= tasks) {
        return;
    }
    const uint32_t base = (first / (H / W)) * D + (first % (H / W)) * W;
    DataCopy(io, gGm[base], stripes);
    DataCopy(io[N], xGm[base], stripes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto output = io[4 * N];
    uint32_t slot = 0;
    for (uint32_t i = first; i < tasks; i += step) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t next = i + step;
        const uint32_t other = 2 * N - slot;
        if (next < tasks) {
            const uint32_t src = (next / (H / W)) * D + (next % (H / W)) * W;
            if (i != first) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            DataCopy(io[other], gGm[src], stripes);
            DataCopy(io[other + N], xGm[src], stripes);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        Cast(denom, io[slot], RoundMode::CAST_NONE, N);
        Cast(value, io[slot + N], RoundMode::CAST_NONE, N);
        // Only signal if a later iteration actually reuses the same buffer.
        if (next + step < tasks) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        slot = other;
        PipeBarrier<PIPE_V>();
        Muls(denom, denom, -1.0f, N);
        PipeBarrier<PIPE_V>();
        Exp(denom, denom, N);
        PipeBarrier<PIPE_V>();
        Adds(denom, denom, 1.0f, N);
        PipeBarrier<PIPE_V>();
        Div(value, value, denom, N);
        PipeBarrier<PIPE_V>();
        Add(value, value, value[2 * W], 2 * W);
        PipeBarrier<PIPE_V>();
        Add(value, value, value[W], W);
        PipeBarrier<PIPE_V>();
        Muls(value, value, 0.25f, W);
        PipeBarrier<PIPE_V>();
        if (i != first) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        Cast(output, value, RoundMode::CAST_NONE, W);
        Sync<HardEvent::V_MTE3>();
        DataCopy(yGm[i * W], output, W);
        if (next < tasks) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void q4_310p_gate_mix(
    GM_ADDR x, GM_ADDR gate, GM_ADDR out, uint32_t rows, uint32_t width)
{
    if (width == 256) {
        Mix<256>(x, gate, out, rows);
    } else if (width == 512) {
        Mix<512>(x, gate, out, rows);
    } else {
        Mix<2048>(x, gate, out, rows);
    }
}

// Injection comes from the 16-aligned [down | inject | pad] projection.
// Reuse its trailing block, never round up an independent [T, 4] view.
template <bool Residual, bool Normalize, bool Affine = false>
__aicore__ inline void RunHC(
    GM_ADDR x, GM_ADDR block, GM_ADDR injection, GM_ADDR weight, GM_ADDR out,
    GM_ADDR normalized, uint32_t rows, uint32_t stride, float eps, uint32_t padded)
{
    GlobalTensor<half> xGm, bGm, iGm, wGm, yGm, zGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), rows * D);
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(block), rows * H);
    iGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(injection), (rows - 1) * stride + 16);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), D);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out), rows * D);
    zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(normalized), padded * D);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ioBuf, valuesBuf, tmpBuf, gammaBuf, blockBuf, scratchBuf;
    constexpr uint32_t SLOT = D + H + 16;
    pipe.InitBuffer(ioBuf, 2 * SLOT * sizeof(half));
    pipe.InitBuffer(valuesBuf, D * sizeof(float));
    pipe.InitBuffer(tmpBuf, D * sizeof(float));
    pipe.InitBuffer(gammaBuf, D * sizeof(float));
    pipe.InitBuffer(blockBuf, H * sizeof(float));
    pipe.InitBuffer(scratchBuf, 2048 * sizeof(float));
    auto io = ioBuf.Get<half>();
    auto v = valuesBuf.Get<float>();
    auto tmp = tmpBuf.Get<float>();
    auto gamma = gammaBuf.Get<float>();
    auto b = blockBuf.Get<float>();
    auto scratch = scratchBuf.Get<float>();
    auto second = scratch[1024];
    auto scalar = scratch[1152];
    auto inv = scratch[1168];
    auto one = scratch[1184];
    auto scale = scratch[1200];
    const BinaryRepeatParams broadcast{1, 1, 0, 8, 8, 0};
    Duplicate(one, 2.0f, 8);
    if constexpr (Normalize) {
        DataCopy(io, wGm, D);
        Sync<HardEvent::MTE2_V>();
        Cast(gamma, io, RoundMode::CAST_NONE, D);

        Duplicate(one[8], 1.0f, 8);
        PipeBarrier<PIPE_V>();
        Adds(gamma, gamma, 1.0f, D);
        Sync<HardEvent::V_MTE2>();
    }
    // Each slot holds its input and both successive outputs. Do not reuse
    // it until the previous normalized GM store has drained.
    const uint32_t first = GetBlockIdx();
    const uint32_t step = GetBlockNum();
    if (first >= rows) {
        return;
    }
    if constexpr (Residual || Affine) {
        DataCopy(io[D + H], iGm[first * stride], 16);
    }
    if constexpr (Residual) {
        DataCopy(io[D], bGm[first * H], H);
    }
    DataCopy(io, xGm[first * D], D);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint32_t slot = 0;
    for (uint32_t t = first; t < rows; t += step) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t other = SLOT - slot;
        const uint32_t next = t + step;
        if (next < rows) {
            if (t != first) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            if constexpr (Residual || Affine) {
                DataCopy(io[other + D + H], iGm[next * stride], 16);
            }
            if constexpr (Residual) {
                DataCopy(io[other + D], bGm[next * H], H);
            }
            DataCopy(io[other], xGm[next * D], D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        auto current = io[slot];
        slot = other;
        if constexpr (Residual) {
            Cast(scalar, current[D + H], RoundMode::CAST_NONE, C);
            Cast(b, current[D], RoundMode::CAST_NONE, H);
        }
        Cast(v, current, RoundMode::CAST_NONE, D);
        if constexpr (Residual) {
            PipeBarrier<PIPE_V>();
            Muls(scalar, scalar, -0.25f, C);
            Duplicate(inv, 0.0f, 8);
            PipeBarrier<PIPE_V>();
            Exp(scalar, scalar, C);
            PipeBarrier<PIPE_V>();
            Adds(scalar, scalar, 1.0f, C);
            PipeBarrier<PIPE_V>();
            Div(inv, one, scalar, C);
            PipeBarrier<PIPE_V>();
            Brcb(scale, inv, 1, {1, 8});
            PipeBarrier<PIPE_V>();
            for (uint32_t h = 0; h < C; ++h) {
                Mul(tmp[h * H], b, scale[h * 8], 64, H / 64, broadcast);
            }
            PipeBarrier<PIPE_V>();
            Add(v, v, tmp, D);
            PipeBarrier<PIPE_V>();
            Cast(current, v, RoundMode::CAST_NONE, D);
            Sync<HardEvent::V_MTE3>();
            DataCopy(yGm[t * D], current, D);
        }
        if constexpr (Normalize) {
            if constexpr (Residual) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                // The residual is rounded before RMS, including the value used for variance.
                Cast(v, current, RoundMode::CAST_NONE, D);
            }
            if constexpr (Affine) {
                Brcb(scale, current[D + H].ReinterpretCast<float>(), 1, {1, 8});
            } else {
                PipeBarrier<PIPE_V>();
                Mul(tmp, v, v, D);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(scratch, tmp, D / 64, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(second, scratch, D / 512, 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(scalar, second, 32, C, 1, 1, 4);
                PipeBarrier<PIPE_V>();
                Muls(scalar, scalar, 1.0f / H, C);
                PipeBarrier<PIPE_V>();
                Adds(scalar, scalar, eps, C);
                PipeBarrier<PIPE_V>();
                Sqrt(scalar, scalar, C);
                PipeBarrier<PIPE_V>();
                Div(inv, one[8], scalar, C);
                PipeBarrier<PIPE_V>();
                Brcb(scale, inv, 1, {1, 8});
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t h = 0; h < C; ++h) {
                Mul(v[h * H], v[h * H], scale[h * 8], 64, H / 64, broadcast);
            }
            PipeBarrier<PIPE_V>();
            Mul(v, v, gamma, D);
            if constexpr (Residual) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();
            Cast(current, v, RoundMode::CAST_NONE, D);
            Sync<HardEvent::V_MTE3>();
            DataCopy(zGm[t * D], current, D);
            // Only the temporary projection input is extended. Each core
            // supplies its last valid row to disjoint, otherwise unused rows.
            if (next >= rows) {
                for (uint32_t extra = rows + first; extra < padded; extra += step) {
                    DataCopy(zGm[extra * D], current, D);
                }
            }
        }
        if (next + step < rows) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

extern "C" __global__ __aicore__ void q4_310p_combine_norm(
    GM_ADDR x, GM_ADDR block, GM_ADDR injection, GM_ADDR weight, GM_ADDR out,
    GM_ADDR normalized, uint32_t rows, uint32_t stride, float eps, uint32_t padded)
{
    RunHC<true, true>(x, block, injection, weight, out, normalized, rows, stride, eps, padded);
}

extern "C" __global__ __aicore__ void q4_310p_group_norm(
    GM_ADDR x, GM_ADDR weight, GM_ADDR out, uint32_t rows, float eps)
{
    RunHC<false, true>(x, x, x, weight, out, out, rows, 0, eps, rows);
}

extern "C" __global__ __aicore__ void q4_310p_affine(
    GM_ADDR x, GM_ADDR weight, GM_ADDR inverse, GM_ADDR out, uint32_t rows)
{
    RunHC<false, true, true>(x, x, inverse, weight, out, out, rows, 16, 0.0f, rows);
}

extern "C" __global__ __aicore__ void q4_310p_combine(
    GM_ADDR x, GM_ADDR block, GM_ADDR injection, GM_ADDR out, uint32_t rows)
{
    RunHC<true, false>(x, block, injection, x, out, out, rows, 272, 0.0f, rows);
}

// Read the 256-channel projection directly out of each padded HC row.
// Keep the original four injection logits in GM for the next combine.
extern "C" __global__ __aicore__ void q4_310p_hc_silu(
    GM_ADDR projected, GM_ADDR out, uint32_t rows, uint32_t packed, uint32_t negative)
{
    constexpr uint32_t W = 256;
    constexpr uint32_t TILE = 16;
    GlobalTensor<half> gm, y;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(projected), rows * 272);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out), rows * W);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ioBuf, xBuf, tmpBuf;
    pipe.InitBuffer(ioBuf, W * TILE * sizeof(half));
    pipe.InitBuffer(xBuf, W * TILE * sizeof(float));
    pipe.InitBuffer(tmpBuf, W * TILE * sizeof(float));
    auto io = ioBuf.Get<half>();
    auto x = xBuf.Get<float>();
    auto tmp = tmpBuf.Get<float>();
    const uint32_t tile = rows < 8 * TILE ? (rows + 7) / 8 : TILE;
    for (uint32_t i = GetBlockIdx() * tile; i < rows; i += GetBlockNum() * tile) {
        const uint32_t count = rows - i < tile ? rows - i : tile;
        const DataCopyParams copy{static_cast<uint16_t>(count), W / 16, 1, 0};
        DataCopy(io, gm[i * 272], copy);
        Sync<HardEvent::MTE2_V>();
        Cast(x, io, RoundMode::CAST_NONE, W * count);
        PipeBarrier<PIPE_V>();
        Muls(x, x, negative ? -0.25f : 0.25f, W * count);
        PipeBarrier<PIPE_V>();
        if (negative) {
            Exp(tmp, x, W * count);
        } else {
            Muls(tmp, x, -1.0f, W * count);
            PipeBarrier<PIPE_V>();
            Exp(tmp, tmp, W * count);
        }
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, W * count);
        PipeBarrier<PIPE_V>();
        Div(x, x, tmp, W * count);
        PipeBarrier<PIPE_V>();
        Cast(io, x, RoundMode::CAST_NONE, W * count);
        Sync<HardEvent::V_MTE3>();
        if (packed) {
            // [K/16, rows, 16] feeds a whole M panel in one strided DMA.
            for (uint32_t k = 0; k < 16; ++k) {
                DataCopy(y[(k * rows + i) * 16], io[k * 16], DataCopyParams{static_cast<uint16_t>(count), 1, 15, 0});
            }
        } else {
            DataCopy(y[i * W], io, W * count);
        }
        Sync<HardEvent::MTE3_MTE2>();
    }
}

// Keep the FP32 reduction in the original runtime. Only the pointwise
// cast and square are combined, so no full FP32 input has to be stored.
template <bool Square>
__aicore__ inline void Pointwise(GM_ADDR x, GM_ADDR other, GM_ADDR out, uint32_t rows)
{
    GlobalTensor<half> input, right;
    GlobalTensor<float> output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), rows * D);
    right.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(other), rows * D);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out), rows * D);
    TPipe pipe;
    TQue<TPosition::VECIN, 2> read;
    TQue<TPosition::VECOUT, 2> write;
    TBuf<TPosition::VECCALC> values;
    pipe.InitBuffer(read, 2, (Square ? D : 2 * D) * sizeof(half));
    pipe.InitBuffer(write, 2, D * sizeof(float));
    pipe.InitBuffer(values, (Square ? 8 : D) * sizeof(float));
    auto rhs = values.Get<float>();
    for (uint32_t t = GetBlockIdx(); t < rows; t += GetBlockNum()) {
        auto in = read.AllocTensor<half>();
        DataCopy(in, input[t * D], D);
        if constexpr (!Square) {
            DataCopy(in[D], right[t * D], D);
        }
        read.EnQue(in);
        in = read.DeQue<half>();
        auto dst = write.AllocTensor<float>();
        Cast(dst, in, RoundMode::CAST_NONE, D);
        if constexpr (!Square) {
            PipeBarrier<PIPE_V>();
            Cast(rhs, in[D], RoundMode::CAST_NONE, D);
        }
        read.FreeTensor(in);
        PipeBarrier<PIPE_V>();
        if constexpr (Square) {
            Mul(dst, dst, dst, D);
        } else {
            Mul(dst, dst, rhs, D);
        }
        write.EnQue(dst);
        dst = write.DeQue<float>();
        DataCopy(output[t * D], dst, D);
        write.FreeTensor(dst);
    }
}

extern "C" __global__ __aicore__ void q4_310p_square(GM_ADDR x, GM_ADDR out, uint32_t rows)
{
    Pointwise<true>(x, x, out, rows);
}

extern "C" __global__ __aicore__ void q4_310p_product(GM_ADDR x, GM_ADDR y, GM_ADDR out, uint32_t rows)
{
    Pointwise<false>(x, y, out, rows);
}

// Expand four FP32 gate scalars inside UB. Input gates are padded to a
// 32-byte block per row by the caller. Write only the final FP16 values.
extern "C" __global__ __aicore__ void q4_310p_ple_gate(
    GM_ADDR x, GM_ADDR gate, GM_ADDR out, uint32_t rows)
{
    GlobalTensor<half> input, output;
    GlobalTensor<float> factors;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), rows * H);
    factors.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate), rows * 8);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out), rows * D);
    TPipe pipe;
    TQue<TPosition::VECIN, 2> read;
    TQue<TPosition::VECOUT, 2> write;
    TBuf<TPosition::VECCALC> temp;
    pipe.InitBuffer(read, 2, (H + 16) * sizeof(half));
    pipe.InitBuffer(write, 2, D * sizeof(half));
    pipe.InitBuffer(temp, (H + D + 64) * sizeof(float));
    auto v = temp.Get<float>();
    auto y = v[H];
    auto weights = v[H + D];
    const BinaryRepeatParams broadcast{1, 1, 0, 8, 8, 0};
    for (uint32_t t = GetBlockIdx(); t < rows; t += GetBlockNum()) {
        auto in = read.AllocTensor<half>();
        DataCopy(in, input[t * H], H);
        DataCopy(in[H].ReinterpretCast<float>(), factors[t * 8], 8);
        read.EnQue(in);
        in = read.DeQue<half>();
        PipeBarrier<PIPE_V>();
        Brcb(weights, in[H].ReinterpretCast<float>(), 1, {1, 8});
        Cast(v, in, RoundMode::CAST_NONE, H);
        read.FreeTensor(in);
        PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < C; ++j) {
            Mul(y[j * H], v, weights[j * 8], 64, H / 64, broadcast);
        }
        auto dst = write.AllocTensor<half>();
        PipeBarrier<PIPE_V>();
        Cast(dst, y, RoundMode::CAST_NONE, D);
        write.EnQue(dst);
        dst = write.DeQue<half>();
        DataCopy(output[t * D], dst, D);
        write.FreeTensor(dst);
    }
}
