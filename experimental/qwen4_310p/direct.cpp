// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;

namespace
{
template <HardEvent E> __aicore__ inline void fence()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
// Eight local heads share one KV head. Cube operates on 16 rows, only
// the first eight are consumed. S covers 512 quartets plus a partial
// quartet rounded to a whole 128-token tile.
constexpr uint32_t D = 256, M = 16, H = 8, N = 128, S = 2176;
constexpr uint32_t PAGE = 64 * D;
} // namespace

extern "C" __global__ __aicore__ void q4_310p_direct(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR indices,
                                                     GM_ADDR meta, GM_ADDR result, uint32_t rows, uint32_t pages,
                                                     uint32_t stride)
{
    TPipe pipe;
    TBuf<TPosition::A1> qa, prob;
    TQue<TPosition::B1, 2> inputs;
    TQue<TPosition::A2, 1> a2;
    TQue<TPosition::B2, 1> b2;
    TQue<TPosition::CO1, 1> c1;
    TQue<TPosition::CO2, 1> c2;
    TBuf<TPosition::VECCALC> scores, tmp, info;
    TBuf<TPosition::VECOUT> weights;
    pipe.InitBuffer(qa, M * D * 2);
    pipe.InitBuffer(prob, M * S * 2);
    pipe.InitBuffer(inputs, 2, N * D * 2);
    pipe.InitBuffer(a2, 1, M * D * 2);
    pipe.InitBuffer(b2, 1, N * D * 2);
    pipe.InitBuffer(c1, 1, M * D * 4);
    pipe.InitBuffer(c2, 1, M * D * 4);
    pipe.InitBuffer(scores, H * S * 4);
    pipe.InitBuffer(tmp, 4096);
    pipe.InitBuffer(info, 1024 * 4);
    pipe.InitBuffer(weights, H * S * 2);
    GlobalTensor<half> q, k, v, out;
    GlobalTensor<int32_t> ix, tbl;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(query), rows * H * D);
    k.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(key), pages * PAGE);
    v.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(value), pages * PAGE);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(result), rows * H * D);
    ix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(indices), rows * 512);
    tbl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(meta), rows * stride);
    auto ids = info.Get<int32_t>();
    auto s = scores.Get<float>();
    auto p = weights.Get<half>();
    auto t = tmp.Get<float>();
    auto maxima = t[512];
    auto broadcast = t[544];
    const BinaryRepeatParams rep{1, 1, 0, 8, 8, 0};
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        DataCopy(ids, ix[row * 512], 512);
        DataCopy(ids[512], tbl[row * stride], stride);
        for (uint32_t h = 0; h < H; ++h) {
            DataCopy(qa.Get<half>()[h * 16], q[(row * H + h) * D], DataCopyParams{16, 1, 0, 15});
        }
        fence<HardEvent::MTE2_MTE1>();
        auto a = a2.AllocTensor<half>();
        LoadData2DParams la{};
        la.repeatTimes = 16;
        la.srcStride = 1;
        LoadData(a, qa.Get<half>(), la);
        a2.EnQue(a);
        a = a2.DeQue<half>();
        fence<HardEvent::MTE2_S>();
        const uint32_t length = ids.GetValue(512 + stride - 1);
        const uint32_t len = length > 0 && length <= (stride - 1) * 64 ? length : 1;
        const uint32_t valid = len < 2052 ? len : 2048 + len % 4;
        const uint32_t tiles = (valid + N - 1) / N;
        // QK^T streams selected NZ quartets to L1. Keep the scores in UB
        // for one FP32 softmax, then stream the same V stripes for PV.
        // No compact KV array or attention mask is allocated in GM.
        for (uint32_t phase = 0; phase < 2; ++phase) {
            auto cache = phase ? v : k;
            auto c = c1.AllocTensor<float>();
            for (uint32_t tile = 0; tile <= tiles; ++tile) {
                if (tile < tiles) {
                    auto in = inputs.AllocTensor<half>();
                    for (uint32_t j = 0; j < N / 4; ++j) {
                        uint32_t i = tile * (N / 4) + j;
                        // ids refer to logical quartets. The last 1..3
                        // tokens are mandatory and never go through top-k.
                        uint32_t logical = i < 512 ? ids.GetValue(i) : len / 4;
                        if (i * 4 >= valid || logical >= len / 4 || logical / 16 >= stride - 1)
                            logical = 0;
                        if (i * 4 < valid && i * 4 + 4 > valid)
                            logical = len / 4;
                        uint32_t page = ids.GetValue(512 + logical / 16);
                        const uint32_t src = (page < pages ? page : 0) * PAGE + (logical % 16) * 64;
                        if (!phase || i * 4 + 4 <= valid || (i * 4 >= valid && len >= 4)) {
                            DataCopy(in[j * 64], cache[src], DataCopyParams{16, 4, 60, N - 4});
                        } else {
                            // Never consume stale V from the incomplete quartet.
                            for (uint32_t z = 0; z < 4; ++z) {
                                uint32_t srcZ = i * 4 + z < valid ? z : 0;
                                DataCopy(in[j * 64 + z * 16], cache[src + srcZ * 16],
                                         DataCopyParams{16, 1, 63, N - 1});
                            }
                        }
                    }
                    inputs.EnQue(in);
                }
                if (!tile)
                    continue;
                auto in = inputs.DeQue<half>();
                auto b = b2.AllocTensor<half>();
                LoadData2DParams lb{};
                if (phase) {
                    lb.repeatTimes = D / 16;
                    lb.srcStride = N / 16;
                    lb.ifTranspose = true;
                    for (uint32_t j = 0; j < N / 16; ++j)
                        LoadData(b[j * D * 16], in[j * 256], lb);
                    auto pa = a2.AllocTensor<half>();
                    la.repeatTimes = N / 16;
                    LoadData(pa, prob.Get<half>()[(tile - 1) * M * N], la);
                    a2.EnQue(pa);
                    a = a2.DeQue<half>();
                } else {
                    lb.repeatTimes = D * N / 256;
                    lb.srcStride = 1;
                    LoadData(b, in, lb);
                }
                inputs.FreeTensor(in);
                b2.EnQue(b);
                b = b2.DeQue<half>();
                MmadParams mm{};
                mm.m = M;
                mm.n = phase ? D : N;
                mm.k = phase ? N : D;
                mm.cmatrixInitVal = !phase || tile == 1;
                Mmad(c, a, b, mm);
                b2.FreeTensor(b);
                if (phase)
                    a2.FreeTensor(a);
                if (!phase) {
                    c1.EnQue(c);
                    c = c1.DeQue<float>();
                    auto z = c2.AllocTensor<float>();
                    DataCopyEnhancedParams mode{};
                    mode.blockMode = BlockMode::BLOCK_MODE_MATRIX;
                    DataCopy(z, c, DataCopyParams{1, N / 16, 0, 0}, mode);
                    c2.EnQue(z);
                    c1.FreeTensor(c);
                    z = c2.DeQue<float>();
                    for (uint32_t h = 0; h < H; ++h)
                        Adds(s[h * S + (tile - 1) * N], z[h * 16], 0.f, 16, N / 16, {1, 1, 2, 32});
                    c2.FreeTensor(z);
                    c = c1.AllocTensor<float>();
                }
            }
            if (phase) {
                c1.EnQue(c);
                c = c1.DeQue<float>();
                auto z = c2.AllocTensor<half>();
                DataCopyEnhancedParams mode{};
                mode.blockMode = BlockMode::BLOCK_MODE_MATRIX;
                DataCopy(z, c, DataCopyParams{1, D / 16, 0, 0}, mode);
                c2.EnQue(z);
                c1.FreeTensor(c);
                z = c2.DeQue<half>();
                for (uint32_t h = 0; h < H; ++h)
                    DataCopy(out[(row * H + h) * D], z[h * 16], DataCopyParams{16, 1, 15, 0});
                c2.FreeTensor(z);
                fence<HardEvent::MTE3_MTE2>();
            } else {
                c1.FreeTensor(c);
                a2.FreeTensor(a);
                PipeBarrier<PIPE_V>();
                Muls(s, s, 1.f / 16, H * S);
                PipeBarrier<PIPE_V>();
                for (uint32_t h = 0; h < H; ++h) {
                    const uint32_t aligned = (valid + 7) / 8 * 8;
                    Duplicate(s[h * S + aligned], -1.e30f, S - aligned);
                }
                // Duplicate only whole 32-byte blocks. Fill the remaining
                // lanes with scalar stores after the vector pipe drains.
                fence<HardEvent::V_S>();
                for (uint32_t h = 0; h < H; ++h) {
                    for (uint32_t u = valid; u % 8; ++u) {
                        s.SetValue(h * S + u, -1.e30f);
                    }
                }
                fence<HardEvent::S_V>();
                PipeBarrier<PIPE_V>();
                for (uint32_t h = 0; h < H; ++h)
                    WholeReduceMax(t[h * 40], s[h * S], 64, S / 64, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                WholeReduceMax(maxima, t, S / 64, H, 1, 1, 5, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                Brcb(broadcast, maxima, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t h = 0; h < H; ++h)
                    Sub(s[h * S], s[h * S], broadcast[h * 8], 64, S / 64, rep);
                PipeBarrier<PIPE_V>();
                Exp(s, s, H * S);
                PipeBarrier<PIPE_V>();
                for (uint32_t h = 0; h < H; ++h)
                    WholeReduceSum(t[h * 40], s[h * S], 64, S / 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(maxima, t, S / 64, H, 1, 1, 5);
                PipeBarrier<PIPE_V>();
                Brcb(broadcast, maxima, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t h = 0; h < H; ++h)
                    Div(s[h * S], s[h * S], broadcast[h * 8], 64, S / 64, rep);
                PipeBarrier<PIPE_V>();
                Cast(p, s, RoundMode::CAST_NONE, H * S);
                fence<HardEvent::V_MTE3>();
                for (uint32_t h = 0; h < H; ++h)
                    DataCopy(prob.Get<half>()[h * 16], p[h * S], DataCopyParams{S / 16, 1, 0, 15});
                fence<HardEvent::MTE3_MTE1>();
            }
        }
    }
}
