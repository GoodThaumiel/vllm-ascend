// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t DIM = 128;
constexpr uint32_t RING = 32;
constexpr uint32_t HISTORY = 16;
constexpr uint32_t MATRIX = DIM * DIM;
constexpr uint32_t PAIR = 2;
constexpr uint32_t STATUS_WORDS = 8;  // Two heads, four ABI tiles per head.
constexpr uint32_t C0 = 16;
constexpr uint32_t BLOCKS = DIM / C0;
constexpr uint32_t PANEL = DIM * C0;

template <HardEvent Event>
__aicore__ inline void Sync()
{
    const auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(Event));
    SetFlag<Event>(id);
    WaitFlag<Event>(id);
}

template <int Variant>
class ReplayCompactBatch {
public:
    __aicore__ inline void Init(
        GM_ADDR checkpoint, GM_ADDR dCache, GM_ADDR kCache, GM_ADDR gCache,
        GM_ADDR slots, GM_ADDR ringSlots, GM_ADDR positions, GM_ADDR bases, GM_ADDR flush,
        GM_ADDR status, uint32_t batch, uint32_t numSlots, uint32_t numRingSlots,
        uint32_t heads, uint64_t checkpointStride, uint64_t dStride, uint64_t kStride, uint64_t gStride)
    {
        checkpoint_.SetGlobalBuffer((__gm__ half*)checkpoint);
        dCache_.SetGlobalBuffer((__gm__ half*)dCache);
        kCache_.SetGlobalBuffer((__gm__ half*)kCache);
        gCache_.SetGlobalBuffer((__gm__ float*)gCache);
        slots_.SetGlobalBuffer((__gm__ int32_t*)slots);
        ringSlots_.SetGlobalBuffer((__gm__ int32_t*)ringSlots);
        positions_.SetGlobalBuffer((__gm__ int32_t*)positions);
        bases_.SetGlobalBuffer((__gm__ int32_t*)bases);
        flush_.SetGlobalBuffer((__gm__ int32_t*)flush);
        status_.SetGlobalBuffer((__gm__ int32_t*)status);
        batch_ = batch;
        numSlots_ = numSlots;
        numRingSlots_ = numRingSlots;
        heads_ = heads;
        checkpointStride_ = checkpointStride;
        dStride_ = dStride;
        kStride_ = kStride;
        gStride_ = gStride;
        pipe_.InitBuffer(statusBuffer_, heads_ * STATUS_WORDS * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t pair = GetBlockIdx(); pair < batch_ * heads_; pair += GetBlockNum()) {
            const uint32_t row = pair / heads_;
            const uint32_t keyHead = pair % heads_;
            const int32_t flush = flush_.GetValue(row);
            if (flush == 0 && keyHead != 0) {
                continue;
            }
            const int32_t slot = slots_.GetValue(row);
            const int32_t pos = positions_.GetValue(row);
            const int32_t base = bases_.GetValue(row);
            const int32_t ringSlot = flush == 0 ? 0 : ringSlots_.GetValue(row);
            const int32_t error = Validate(slot, ringSlot, pos, base, flush);
            if (error != 0 || slot == 0 || flush == 0 || pos == 0) {
                if (keyHead == 0) {
                    WriteStatus(row * heads_ * STATUS_WORDS, heads_ * STATUS_WORDS, error);
                }
                continue;
            }
            if (!heavyReady_) {
                InitFoldBuffers();
                heavyReady_ = true;
            }
            FoldPair(keyHead, slot, ringSlot, static_cast<uint32_t>(pos), static_cast<uint32_t>(base));
            WriteStatus(pair * STATUS_WORDS, STATUS_WORDS, 0);
        }
    }

private:
    __aicore__ inline void InitFoldBuffers()
    {
        pipe_.InitBuffer(checkpointIn_, MATRIX * sizeof(half));
        pipe_.InitBuffer(checkpointOut_, MATRIX * sizeof(half));
        pipe_.InitBuffer(keyIn_, HISTORY * DIM * sizeof(half));
        pipe_.InitBuffer(deltaIn_, HISTORY * DIM * sizeof(half));
        pipe_.InitBuffer(deltas_, HISTORY * DIM * sizeof(float));
        pipe_.InitBuffer(state_, MATRIX * sizeof(float));
        pipe_.InitBuffer(gates_, 2 * RING * sizeof(float));
        if constexpr (Variant == 4) {
            // Keep the checkpoint in NZ during the epilogue so each column
            // strip goes directly back to its ND columns with strided DMA.
            pipe_.InitBuffer(a1_, PANEL * sizeof(half));
            pipe_.InitBuffer(b1_, PANEL * sizeof(half));
            pipe_.InitBuffer(a2_, 1, PANEL * sizeof(half));
            pipe_.InitBuffer(b2_, 1, PANEL * sizeof(half));
            pipe_.InitBuffer(c1_, 1, MATRIX * sizeof(float));
            pipe_.InitBuffer(c2_, 1, MATRIX * sizeof(float));
            pipe_.InitBuffer(packed_, PANEL * sizeof(half));
            pipe_.InitBuffer(packOffsets_, PANEL * sizeof(uint32_t));
            auto offsets = packOffsets_.Get<uint32_t>();
            for (uint32_t row = 0; row < DIM; ++row) {
                for (uint32_t history = 0; history < HISTORY; ++history) {
                    offsets.SetValue(row * HISTORY + history, (history * DIM + row) * sizeof(half));
                }
            }
            Sync<HardEvent::S_V>();
        } else {
            pipe_.InitBuffer(keys_, HISTORY * DIM * sizeof(float));
            pipe_.InitBuffer(outer_, MATRIX * sizeof(float));
        }
    }

    __aicore__ inline int32_t Validate(int32_t slot, int32_t ringSlot, int32_t pos,
                                      int32_t base, int32_t flush) const
    {
        if (slot < 0 || static_cast<uint32_t>(slot) >= numSlots_) return 1;
        if (slot == 0) return (pos != 0 || base != 0 || flush != 0) ? 4 : 0;
        if (flush != 0 && (ringSlot < 0 || static_cast<uint32_t>(ringSlot) >= numRingSlots_)) return 6;
        if (pos < 0 || static_cast<uint32_t>(pos) > HISTORY) return 2;
        if (base < 0 || static_cast<uint32_t>(base) >= RING) return 3;
        return (flush != 0 && flush != 1) ? 5 : 0;
    }

    __aicore__ inline void ReadRing(LocalTensor<half> dest, GlobalTensor<half>& source,
                                    uint64_t offset, uint32_t base, uint32_t pos)
    {
        const uint32_t first = pos < RING - base ? pos : RING - base;
        DataCopy(dest, source[offset + base * DIM], first * DIM);
        if (pos > first) {
            DataCopy(dest[first * DIM], source[offset], (pos - first) * DIM);
        }
    }

    __aicore__ inline void FoldPair(uint32_t keyHead, uint32_t slot, uint32_t ringSlot,
                                     uint32_t pos, uint32_t base)
    {
        auto keyIn = keyIn_.Get<half>();
        const uint64_t kOffset = static_cast<uint64_t>(ringSlot) * kStride_ + keyHead * RING * DIM;
        if constexpr (Variant == 4) {
            auto b = PrepareCubeKey(keyIn, kOffset, pos, base);
            for (uint32_t h = 0; h < PAIR; ++h) {
                FoldCubeHead(keyHead * PAIR + h, slot, ringSlot, pos, base, b);
            }
            b2_.FreeTensor(b);
        } else {
            auto keys = keys_.Get<float>();
            ReadRing(keyIn, kCache_, kOffset, base, pos);
            Sync<HardEvent::MTE2_V>();
            Cast(keys, keyIn, RoundMode::CAST_NONE, pos * DIM);
            for (uint32_t h = 0; h < PAIR; ++h) {
                FoldHead(keyHead * PAIR + h, slot, ringSlot, pos, base, keys);
            }
        }
        // All reads of the bulk inputs complete before the next pair reuses UB.
        Sync<HardEvent::V_MTE2>();
    }

    __aicore__ inline void FoldHead(uint32_t head, uint32_t slot, uint32_t ringSlot,
                                     uint32_t pos, uint32_t base, LocalTensor<float> keys)
    {
        const uint64_t stateOffset = static_cast<uint64_t>(slot) * checkpointStride_ + head * MATRIX;
        const uint64_t dOffset = static_cast<uint64_t>(ringSlot) * dStride_ + head * RING * DIM;
        const uint64_t gOffset = static_cast<uint64_t>(ringSlot) * gStride_ + head * RING;
        auto checkpointIn = checkpointIn_.Get<half>();
        auto checkpointOut = checkpointOut_.Get<half>();
        auto deltaIn = deltaIn_.Get<half>();
        auto deltas = deltas_.Get<float>();
        auto gates = gates_.Get<float>();
        auto decay = gates[RING];
        auto state = state_.Get<float>();
        auto outer = outer_.Get<float>();
        DataCopy(checkpointIn, checkpoint_[stateOffset], MATRIX);
        ReadRing(deltaIn, dCache_, dOffset, base, pos);
        DataCopy(gates, gCache_[gOffset], RING);
        Sync<HardEvent::MTE2_V>();
        Cast(state, checkpointIn, RoundMode::CAST_NONE, MATRIX);
        Cast(deltas, deltaIn, RoundMode::CAST_NONE, pos * DIM);
        Exp(decay, gates, RING);
        Sync<HardEvent::V_S>();
        // H_end = H_start * product(decay) + sum_i (suffix_i * D_i) outer K_i.
        // Weight the D rows in FP32 and leave the state tile on the vector pipe.
        float suffix = 1.0f;
        for (uint32_t i = pos; i != 0; --i) {
            const uint32_t physical = (base + i - 1) & (RING - 1);
            auto delta = deltas[(i - 1) * DIM];
            Muls(delta, delta, suffix, DIM);
            suffix *= decay.GetValue(physical);
        }
        Muls(state, state, suffix, MATRIX);
        PipeBarrier<PIPE_V>();
        constexpr uint32_t stateShape[2] = {DIM, DIM};
        constexpr uint32_t deltaShape[2] = {DIM, 1};
        for (uint32_t i = 0; i < pos; ++i) {
            auto key = keys[i * DIM];
            Broadcast<float, 2, 1>(outer, deltas[i * DIM], stateShape, deltaShape);
            PipeBarrier<PIPE_V>();
            if constexpr (Variant == 3) {
                MulAddDst(state, outer, key, 64, DIM, {1, 1, 1, 16, 16, 0});
                MulAddDst(state[64], outer[64], key[64], 64, DIM, {1, 1, 1, 16, 16, 0});
            } else {
                Mul(outer, outer, key, 64, DIM, {1, 1, 1, 16, 16, 0});
                Mul(outer[64], outer[64], key[64], 64, DIM, {1, 1, 1, 16, 16, 0});
                PipeBarrier<PIPE_V>();
                Add(state, state, outer, MATRIX);
            }
            PipeBarrier<PIPE_V>();
        }
        Cast(checkpointOut, state, RoundMode::CAST_NONE, MATRIX);
        Sync<HardEvent::V_MTE3>();
        DataCopy(checkpoint_[stateOffset], checkpointOut, MATRIX);
        Sync<HardEvent::MTE3_V>();
        Sync<HardEvent::V_MTE2>();
    }

    __aicore__ inline LocalTensor<half> PrepareCubeKey(
        LocalTensor<half> key, uint64_t offset, uint32_t pos, uint32_t base)
    {
        ReadRing(key, kCache_, offset, base, pos);
        Sync<HardEvent::MTE2_V>();
        if (pos < HISTORY) {
            Duplicate(key[pos * DIM], static_cast<half>(0), (HISTORY - pos) * DIM);
        }
        Sync<HardEvent::V_MTE3>();
        auto b1 = b1_.Get<half>();
        for (uint32_t col = 0; col < BLOCKS; ++col) {
            DataCopy(b1[col * C0 * C0], key[col * C0], DataCopyParams{C0, 1, BLOCKS - 1, 0});
        }
        // UB to L1 is MTE3. An A1/B1 queue normally waits for MTE2.
        Sync<HardEvent::MTE3_MTE1>();
        auto b = b2_.AllocTensor<half>();
        LoadData2DParams load{};
        load.repeatTimes = BLOCKS;
        load.srcStride = 1;
        load.ifTranspose = true;
        LoadData(b, b1, load);
        b2_.EnQue(b);
        return b2_.DeQue<half>();
    }

    __aicore__ inline void FoldCubeHead(
        uint32_t head, uint32_t slot, uint32_t ringSlot, uint32_t pos, uint32_t base, LocalTensor<half> b)
    {
        const uint64_t stateOffset = static_cast<uint64_t>(slot) * checkpointStride_ + head * MATRIX;
        const uint64_t dOffset = static_cast<uint64_t>(ringSlot) * dStride_ + head * RING * DIM;
        const uint64_t gOffset = static_cast<uint64_t>(ringSlot) * gStride_ + head * RING;
        auto checkpointIn = checkpointIn_.Get<half>();
        auto checkpointOut = checkpointOut_.Get<half>();
        auto deltaIn = deltaIn_.Get<half>();
        auto deltas = deltas_.Get<float>();
        auto gates = gates_.Get<float>();
        auto decay = gates[RING];
        auto packed = packed_.Get<half>();
        auto state = state_.Get<float>();
        ReadRing(deltaIn, dCache_, dOffset, base, pos);
        DataCopy(gates, gCache_[gOffset], RING);
        for (uint32_t col = 0; col < BLOCKS; ++col) {
            DataCopy(checkpointIn[col * PANEL], checkpoint_[stateOffset + col * C0],
                     DataCopyParams{DIM, 1, BLOCKS - 1, 0});
        }
        Sync<HardEvent::MTE2_V>();
        Cast(deltas, deltaIn, RoundMode::CAST_NONE, pos * DIM);
        Exp(decay, gates, RING);
        Sync<HardEvent::V_S>();
        float suffix = 1.0f;
        for (uint32_t i = pos; i != 0; --i) {
            auto delta = deltas[(i - 1) * DIM];
            Muls(delta, delta, suffix, DIM);
            suffix *= decay.GetValue((base + i - 1) & (RING - 1));
        }
        PipeBarrier<PIPE_V>();
        // Round only the weighted D panel for Cube. The checkpoint decay
        // and sum with the FP32 accumulator stay in FP32.
        Cast(deltaIn, deltas, RoundMode::CAST_NONE, pos * DIM);
        if (pos < HISTORY) {
            Duplicate(deltaIn[pos * DIM], static_cast<half>(0), (HISTORY - pos) * DIM);
        }
        PipeBarrier<PIPE_V>();
        Gather(packed, deltaIn, packOffsets_.Get<uint32_t>(), 0, PANEL);
        Sync<HardEvent::V_MTE3>();
        auto a1 = a1_.Get<half>();
        DataCopy(a1, packed, DataCopyParams{1, PANEL / C0, 0, 0});
        Sync<HardEvent::MTE3_MTE1>();
        auto a = a2_.AllocTensor<half>();
        LoadData2DParams load{};
        load.repeatTimes = BLOCKS;
        load.srcStride = 1;
        LoadData(a, a1, load);
        a2_.EnQue(a);
        a = a2_.DeQue<half>();
        auto c = c1_.AllocTensor<float>();
        MmadParams mma{};
        mma.m = DIM;
        mma.n = DIM;
        mma.k = HISTORY;
        mma.cmatrixInitVal = true;
        Mmad(c, a, b, mma);
        c1_.EnQue(c);
        a2_.FreeTensor(a);
        c = c1_.DeQue<float>();
        auto update = c2_.AllocTensor<float>();
        DataCopyEnhancedParams drain{};
        drain.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(update, c, DataCopyParams{BLOCKS, BLOCKS, 0, 0}, drain);
        c2_.EnQue(update);
        c1_.FreeTensor(c);

        Cast(state, checkpointIn, RoundMode::CAST_NONE, MATRIX);
        PipeBarrier<PIPE_V>();
        Muls(state, state, suffix, MATRIX);
        update = c2_.DeQue<float>();
        PipeBarrier<PIPE_V>();
        Add(state, state, update, MATRIX);
        PipeBarrier<PIPE_V>();
        Cast(checkpointOut, state, RoundMode::CAST_NONE, MATRIX);
        c2_.FreeTensor(update);
        Sync<HardEvent::V_MTE3>();
        for (uint32_t col = 0; col < BLOCKS; ++col) {
            DataCopy(checkpoint_[stateOffset + col * C0], checkpointOut[col * PANEL],
                     DataCopyParams{DIM, 1, 0, BLOCKS - 1});
        }
        Sync<HardEvent::MTE3_V>();
        Sync<HardEvent::V_MTE2>();
    }

    __aicore__ inline void WriteStatus(uint32_t offset, uint32_t count, int32_t error)
    {
        auto status = statusBuffer_.Get<int32_t>();
        Duplicate(status, error, count);
        Sync<HardEvent::V_MTE3>();
        DataCopy(status_[offset], status, count);
        Sync<HardEvent::MTE3_V>();
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> checkpointIn_, checkpointOut_, keyIn_, deltaIn_;
    TBuf<QuePosition::VECCALC> keys_, deltas_, gates_, state_, outer_, statusBuffer_;
    TBuf<QuePosition::VECCALC> packed_, packOffsets_;
    TBuf<TPosition::A1> a1_;
    TBuf<TPosition::B1> b1_;
    TQue<TPosition::A2, 1> a2_;
    TQue<TPosition::B2, 1> b2_;
    TQue<TPosition::CO1, 1> c1_;
    TQue<TPosition::CO2, 1> c2_;
    GlobalTensor<half> checkpoint_, dCache_, kCache_;
    GlobalTensor<float> gCache_;
    GlobalTensor<int32_t> slots_, ringSlots_, positions_, bases_, flush_, status_;
    uint32_t batch_, numSlots_, numRingSlots_, heads_;
    uint64_t checkpointStride_, dStride_, kStride_, gStride_;
    bool heavyReady_ = false;
};
}  // namespace

extern "C" __global__ __aicore__ void replayssm_sd_310p_compact_batch(
    GM_ADDR checkpoint, GM_ADDR dCache, GM_ADDR kCache, GM_ADDR gCache,
    GM_ADDR slots, GM_ADDR ringSlots, GM_ADDR positions, GM_ADDR bases, GM_ADDR flush, GM_ADDR status,
    uint32_t batch, uint32_t numSlots, uint32_t numRingSlots, uint32_t heads, uint64_t checkpointStride,
    uint64_t dStride, uint64_t kStride, uint64_t gStride, uint32_t variant)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (variant == 3) {
        ReplayCompactBatch<3> op;
        op.Init(checkpoint, dCache, kCache, gCache, slots, ringSlots, positions, bases, flush,
                status, batch, numSlots, numRingSlots, heads, checkpointStride, dStride, kStride, gStride);
        op.Process();
    } else {
        ReplayCompactBatch<2> op;
        op.Init(checkpoint, dCache, kCache, gCache, slots, ringSlots, positions, bases, flush,
                status, batch, numSlots, numRingSlots, heads, checkpointStride, dStride, kStride, gStride);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void replayssm_sd_310p_compact_cube(
    GM_ADDR checkpoint, GM_ADDR dCache, GM_ADDR kCache, GM_ADDR gCache,
    GM_ADDR slots, GM_ADDR ringSlots, GM_ADDR positions, GM_ADDR bases, GM_ADDR flush, GM_ADDR status,
    uint32_t batch, uint32_t numSlots, uint32_t numRingSlots, uint32_t heads, uint64_t checkpointStride,
    uint64_t dStride, uint64_t kStride, uint64_t gStride, uint32_t variant)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC);
    ReplayCompactBatch<4> op;
    op.Init(checkpoint, dCache, kCache, gCache, slots, ringSlots, positions, bases, flush,
            status, batch, numSlots, numRingSlots, heads, checkpointStride, dStride, kStride, gStride);
    op.Process();
}
