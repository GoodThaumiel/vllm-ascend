        // Fixed inference contract: four adjacent BF16 channels, 2048 each.
        if (rowStart >= rowEnd) return;
        constexpr int D=8192, H=2048;
        auto raw=resource.ubBuf.template GetBufferByByte<uint8_t>(0);
        auto input=raw.template ReinterpretCast<Element>();
        auto output=raw[32768].template ReinterpretCast<Element>();
        auto x=raw[65536].template ReinterpretCast<float>();
        auto a=raw[98304].template ReinterpretCast<float>();
        auto weight=raw[131072].template ReinterpretCast<float>();
        auto sum=raw[163840].template ReinterpretCast<float>();
        auto scale=raw[163872].template ReinterpretCast<float>();
        auto one=raw[164128].template ReinterpretCast<float>();
        DataCopy(weight,gGamma,D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        DataCopy(input,gX[rowStart*D],D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate(one,1.f,32);
        Duplicate(sum,0.f,8);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        Adds(weight,weight,1.f,D);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        for(uint32_t i=rowStart;i<rowEnd;++i){
            unsigned s=(i-rowStart)&1;
            event_t e=static_cast<event_t>(s), other=static_cast<event_t>(s^1);
            if(i+1<rowEnd){
                WaitFlag<HardEvent::V_MTE2>(other);
                DataCopy(input[(s^1)*D],gX[(i+1)*D],D);
                SetFlag<HardEvent::MTE2_V>(other);
            }
            WaitFlag<HardEvent::MTE2_V>(e);
            Cast(x,input[s*D],RoundMode::CAST_NONE,D);
            SetFlag<HardEvent::V_MTE2>(e);
            PipeBarrier<PIPE_V>();
            Mul(a,x,x,D);
            PipeBarrier<PIPE_V>();
            // Same half-tree and 64-float last reduction as CANN.
            #pragma unroll
            for(int width=1024;width>=64;width/=2){
                #pragma unroll
                for(int j=0;j<4;++j) Add(a[j*H],a[j*H],a[j*H+width],width);
                PipeBarrier<PIPE_V>();
            }
            AscendCUtils::SetMask<float>(64);
            #pragma unroll
            for(int j=0;j<4;++j) WholeReduceSum<float,false>(sum[j],a[j*H],64,1,0,1,0);
            SetMaskNorm(); ResetMask();
            PipeBarrier<PIPE_V>();
            Brcb(scale,sum,1,{1,8}); PipeBarrier<PIPE_V>();
            Muls(scale,scale,1.f/H,32); PipeBarrier<PIPE_V>();
            Adds(scale,scale,eps,32); PipeBarrier<PIPE_V>();
            Sqrt(scale,scale,32); PipeBarrier<PIPE_V>();
            Div(scale,one,scale,32); PipeBarrier<PIPE_V>();
            const BinaryRepeatParams bc{1,1,0,8,8,0};
            SetMaskCount(); SetVectorMask<float,MaskMode::COUNTER>(H);
            #pragma unroll
            for(int j=0;j<4;++j) Mul<float,false>(a[j*H],x[j*H],scale[j*8],MASK_PLACEHOLDER,1,bc);
            SetMaskNorm(); ResetMask();
            PipeBarrier<PIPE_V>();
            Mul(a,a,weight,D);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(e);
            Cast(output[s*D],a,RoundMode::CAST_RINT,D);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(e);
            WaitFlag<HardEvent::V_MTE3>(e);
            DataCopy(gXn[i*D],output[s*D],D);
            SetFlag<HardEvent::MTE3_V>(e);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
