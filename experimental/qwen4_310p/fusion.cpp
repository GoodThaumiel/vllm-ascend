// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;

template <HardEvent Event> __aicore__ inline void Sync()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

extern "C" __global__ __aicore__ void q4_310p_project_gate(GM_ADDR input, GM_ADDR low, GM_ADDR weight,
                                                           GM_ADDR result, uint32_t rows)
{
    // One weight panel covers 32 adjacent output columns in each of four
    // streams. Keep it in L0B while walking M rows at a time.
    constexpr uint32_t M = 64, N = M * 128, W = N / 4;
    TPipe pipe;
    TBuf<TPosition::A1> a1;
    TBuf<TPosition::B1> b1;
    TQue<TPosition::A2, 1> a2;
    TQue<TPosition::B2, 1> b2;
    TQue<TPosition::CO1, 2> c1;
    TQue<TPosition::CO2, 2> c2;
    TQue<TPosition::VECIN, 2> inputs;
    TQue<TPosition::VECOUT, 1> outputs;
    TBuf<TPosition::VECCALC> vals, gate;
    pipe.InitBuffer(a1, M * 256 * 2);
    pipe.InitBuffer(b1, 128 * 256 * 2);
    pipe.InitBuffer(a2, 1, M * 256 * 2);
    pipe.InitBuffer(b2, 1, 128 * 256 * 2);
    pipe.InitBuffer(c1, 2, N * 4);
    pipe.InitBuffer(c2, 2, N * 2);
    pipe.InitBuffer(inputs, 2, N * 2);
    pipe.InitBuffer(outputs, 1, W * 2);
    pipe.InitBuffer(vals, N * 4);
    pipe.InitBuffer(gate, N * 4);
    GlobalTensor<half> x, l, w, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(input), rows * 8192);
    l.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(low), rows * 256);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), 8192 * 256);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(result), rows * 2048);

    auto value = vals.Get<float>();
    auto denom = gate.Get<float>();
    // NZ weights [K/16, 8192, 16]. Eight cores own disjoint output stripes.
    for (uint32_t col = GetBlockIdx() * 32; col < 2048; col += 256)
    {
        for (uint32_t c = 0; c < 4; ++c)
        {
            DataCopy(b1.Get<half>()[c * 512], w[(c * 2048 + col) * 16], DataCopyParams{16, 32, 8160, 96});
        }
        Sync<HardEvent::MTE2_MTE1>();
        auto b = b2.AllocTensor<half>();
        LoadData2DParams lb{};
        lb.repeatTimes = 128;
        lb.srcStride = 1;
        LoadData(b, b1.Get<half>(), lb);
        b2.EnQue(b);
        b = b2.DeQue<half>();
        Sync<HardEvent::MTE1_MTE2>();
        // Overlap projection of tile i with gating of i-1. One drain iteration.
        // Rows outside the last tile stay local and never enter the reduction.
        for (uint32_t row = 0; row < rows + M; row += M)
        {
            if (row < rows)
            {
                uint16_t len = rows - row < M ? rows - row : M;
                for (uint32_t kb = 0; kb < 16; ++kb)
                {
                    DataCopy(a1.Get<half>()[kb * M * 16], l[row * 256 + kb * 16], DataCopyParams{len, 1, 15, 0});
                }
                Sync<HardEvent::MTE2_MTE1>();
                auto a = a2.AllocTensor<half>();
                LoadData2DParams la{};
                la.repeatTimes = 16;
                la.srcStride = M / 16;
                for (uint32_t mb = 0; mb < M / 16; ++mb)
                {
                    LoadData(a[mb * 4096], a1.Get<half>()[mb * 256], la);
                }
                a2.EnQue(a);
                a = a2.DeQue<half>();
                auto c = c1.AllocTensor<float>();
                MmadParams mm{};
                mm.m = M;
                mm.n = 128;
                mm.k = 256;
                mm.cmatrixInitVal = true;
                Mmad(c, a, b, mm);
                c1.EnQue(c);
                a2.FreeTensor(a);
                Sync<HardEvent::MTE1_MTE2>();
                auto tmp = inputs.AllocTensor<half>();
                for (uint32_t nb = 0; nb < 8; ++nb)
                {
                    DataCopy(tmp[nb * M * 16], x[row * 8192 + col + (nb / 2) * 2048 + (nb % 2) * 16],
                             DataCopyParams{len, 1, 511, 0});
                }
                inputs.EnQue(tmp);
                c = c1.DeQue<float>();
                auto z = c2.AllocTensor<half>();
                DataCopyEnhancedParams drain{};
                drain.blockMode = BlockMode::BLOCK_MODE_MATRIX;
                // CO1 FP32 -> UB FP16 mirrors the materialized linear output.
                // Keep the same NZ order for x, then fold across streams only.
                DataCopy(z, c, DataCopyParams{1, N / 256, 0, 0}, drain);
                c2.EnQue(z);
                c1.FreeTensor(c);
            }
            if (row > 0)
            {
                uint32_t outRow = row - M;
                uint16_t len = rows - outRow < M ? rows - outRow : M;
                auto tmp = inputs.DeQue<half>();
                Cast(value, tmp, RoundMode::CAST_NONE, N);
                inputs.FreeTensor(tmp);
                auto z = c2.DeQue<half>();
                Cast(denom, z, RoundMode::CAST_NONE, N);
                c2.FreeTensor(z);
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
                auto out = outputs.AllocTensor<half>();
                Cast(out, value, RoundMode::CAST_NONE, W);
                outputs.EnQue(out);
                out = outputs.DeQue<half>();
                for (uint32_t nb = 0; nb < 2; ++nb)
                {
                    DataCopy(y[outRow * 2048 + col + nb * 16], out[nb * M * 16], DataCopyParams{len, 1, 0, 127});
                }
                outputs.FreeTensor(out);
            }
        }
        b2.FreeTensor(b);
    }
}
