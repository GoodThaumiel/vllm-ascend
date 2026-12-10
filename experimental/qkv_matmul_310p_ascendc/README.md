# Ascend310P3 QKV FP16 MatMul

独立工程，用于复现 0.30.0 prefill/mixed batch 的 QKV 投影并和原生路径做单算子对比。算子计算 `Y = X @ W.T`，无 bias，固定 `K=2048`、`N=6144`，支持 `1 <= M <= 8192`。

| 张量 | 逻辑形状 | 物理形状 |
| --- | --- | --- |
| X | `[M, 2048]` | NZ `[128, ceil(M / 16), 16, 16]` |
| W | `[6144, 2048]` | NZ `[128, 384, 16, 16]` |
| Y | `[M, 6144]` | ND `[M, 6144]` |

Torch binding 可接收带原生 FRACTAL_NZ descriptor 的矩阵，也可接收按上述字节顺序打包的连续 4D tensor。后者接受 torch_npu 为普通 4D 张量使用的 ND 或 NCHW 基础格式标签。动态尾块按 16 行向上对齐读入和计算，只写回逻辑有效行。

每个 Cube 核负责一组不相交的 128 列，权重 panel 在 L1 中复用。每个输出 tile 以 256×128×128 的 M/N/K 分块运行 16 次低阶 `Mmad`，首个 K 块清空 L0C，其余块累加。默认测试 FP32 L0C 累加，按 NZ 条带搬到 UB，再用 M200 已验证的 `CAST_NONE` 转成 FP16，随后按条带写出 ND。满 tile 时 FP32 路径使用 128 KiB L0C 和 192 KiB UB。初版 FP16 L0C 可用 `--accum-dtype fp16` 单独计时。写回方式参考 [Ascend C 耦合架构示例](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_00007.html)。

## 上机清单

从 `vllm-ascend` 根目录执行，使用已加载 CANN 9.2.1 和 torch_npu 的 310P3 容器。只编译实验目录。

```bash
OP=experimental/qkv_matmul_310p_ascendc
cmake -S "$OP" -B "$OP/build-c921" \
  -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend310P3 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$OP/build-c921" --parallel
readelf -d "$OP/build-c921/libqkv_matmul_310p_torch.so" | grep -E 'NEEDED|RUNPATH'
ldd "$OP/build-c921/libqkv_matmul_310p_torch.so" | grep qkv_matmul_310p_kernel
```

先验证布局和精度。首段每行设置两个分属不同 K 块的非零元素，用精确输出核对 K 累加、NZ 方向、尾块和输出前后的哨兵行，分别覆盖 native NZ descriptor 和手工打包输入，同时记录两种输入的格式标签。第二段用相同随机输入比较 CPU FP32 reference、原生输出和自研输出。

```bash
python3 -m experimental.qkv_matmul_310p_ascendc.bench \
  --device 0 --stage check --output /tmp/qkv310p-check.json
```

精度通过后分别抓 profile。两边的权重都预先转为 NZ。原生默认从 ND 激活调用 `F.linear`，与当前分支的 unquantized linear 入口一致。脚本记录 `F.linear` 返回的格式（2 为 ND，29 为 NZ）。跨镜像对比时，分别记录 device MatMul 的输出格式和返回格式，并检查前后的 `TransData` 是否转换了激活或结果。自研 `custom` 在计时前转好激活 NZ，`custom-from-nd` 则把激活转换算入时延。若要给两边传完全相同的 NZ tensors，可另跑 `--impl both --native-input-format nz`。只有测原生的 `--impl native` 可在旧镜像直接用同一脚本，无需自研库。[TorchNPU 矩阵乘分派源码](https://github.com/Ascend/op-plugin/blob/master/op_plugin/ops/opapi/MmKernelNpuOpApi.cpp)

310P3 上用 `--no-timing` 跳过 NPU Event 计时，避免 `aclrtEventElapsedTime` 返回 `107006`。每组先提交 1 次输出检查和 10 次预热，再提交 100 次正式调用。JSON 记录配置、格式及调用次数，设备时延从 msprof 的逐次记录计算。

脚本默认用 `--jit-compile off` 对齐 310P 服务 worker 的 `set_compile_mode(jit_compile=False)`。若需复现旧脚本的分派，用 `--jit-compile inherit` 保留容器默认值。定位分派时在同一容器分别用两个新进程测 `--impl native --rows 4001`，保持其他参数一致，并核对输入格式、`OP Type` 和前后 `TransData`。默认的 ND 激活与 NZ 权重适合验证 `MatMulWeightNz`，改成 NZ 激活可能走另一条分派。

```bash
ROWS=4001
ACCUM=fp32
for impl in native custom custom-from-nd; do
  msprof --output="/tmp/qkv310p-prof-$ROWS-$impl-$ACCUM" \
    --application="python3 -m experimental.qkv_matmul_310p_ascendc.bench \
      --device 0 --stage perf --impl $impl --rows $ROWS --accum-dtype $ACCUM \
      --no-timing --warmup 10 --repeats 100 --output /tmp/qkv310p-$ROWS-$impl-$ACCUM.json"
done
```

可将 `ROWS` 改为 4096 检查对齐整块，也可用 `ACCUM=fp16` 重测原 FP16 自研路径作为性能对照。每个 profile 只放一个 M，便于在自定义 launch 缺少 shape 标注时归属样本。回传 perf JSON 和对应的逐次算子记录，重点比较 native MatMul、`qkv_matmul_310p_fp32_accum` 的设备耗时，以及从 ND 激活出发时前置 `TransData` 的开销。统计 p50/p90 时排除每条路径的前 11 次 MatMul。

## 8192 行的 FP32 输出写回消融

对同一套 FP32 累加内核分别配置 `-DQKV_COMBINE_ND_STORE=OFF` 和
`ON`。满 256×128 输出 tile 按 128 行两次重复 Cast，保持
`CAST_NONE`。Cast 的目的 repeat stride 为 8 个 32B 块，直接把
256 行写成 ND。每 tile 以一次 strided DataCopy 写出每行 256B，
对照分成八次 32B 行突发。UB 总分配保持 192 KiB，仍只写有效行。

两库分别执行 `--stage check --impl both --rows 8192`。用带前后
哨兵的布局检查验证 8191/8192 尾块，随机输出按原精度门槛对照 CPU。
对照两库的 `output_sha256`，再分别用
`--stage perf --rows 6144 8192 --wall-timing --warmup 5 --repeats 25`
测 `native`、`custom` 和 `custom-from-nd`。原生从 ND 输入的
时延与 `custom-from-nd` 对应同一入口。
用 `--impl native --native-input-format nz-from-nd` 另外测
显式转换激活后调用原生的完整路径，与直接 ND 调用和预先手工转好 NZ
分别对照。输出仍需核对格式、参考精度和指纹。

## 宽权重面板与临时显存

在开启整行写回的基础上，以 `-DQKV_WIDE_PANEL=ON` 对比
192×192 与 256×128 输出 tile，两者的 K tile 都是 128。192×192
把列面板从 48 个减至 32 个，满批激活读量约降三分之一。L1 的完整
权重面板和活跃 A 分片合计 816 KiB，L0A/L0B 各 48 KiB，L0C
144 KiB，FP32 写回继续使用 216 KiB UB。所有容量由绑定从实际
设备配置校验。按列并行的 8 核各处理 4 个等宽面板。

```bash
for variant in OFF ON; do
  build="$RESULTS/qkv-panel-$variant"
  cmake -S experimental/qkv_matmul_310p_ascendc -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DQKV_COMBINE_ND_STORE=ON -DQKV_WIDE_PANEL="$variant"
  cmake --build "$build" -j2
done

python3 -m experimental.qkv_matmul_310p_ascendc.bench --stage check \
  --impl compare-online --rows 8192 --library "$RESULTS/qkv-panel-ON/libqkv_matmul_310p_torch.so" \
  --output "$RESULTS/qkv-panel-check.json"

for run in OFF-1 ON-1 ON-2 OFF-2; do
  build="$RESULTS/qkv-panel-${run%-*}"
  python3 -m experimental.qkv_matmul_310p_ascendc.bench --stage perf \
    --impl compare-online --rows 6144 7680 8192 --wall-timing --warmup 5 --repeats 25 \
    --library "$build/libqkv_matmul_310p_torch.so" --output "$RESULTS/qkv-panel-$run.json"
done
```

三路共用 ND 激活与 NZ 权重，原生在线转 NZ 和自研均包含输入转换，
输出需为 ND。精度检查对 CPU FP32 参考记录误差，并核对三路输出的
位模式哈希。allocator 峰值单独测量，每次以输入和权重已就绪为
起点，统计一次投影上额外分配的显存。

310P3 / CANN 9.2.1 的两组交错采样结果见下表。每个时延为两轮
同步 wall p50 的中位数，原生两列取宽面板运行中的同进程对照。

| M | 原生 ND | 原生在线 NZ | 256×128 自研 | 192×192 自研 | 临时峰值 ND / 在线 NZ / 自研 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6144 | 5.936 ms | 5.497 ms | 5.146 ms | 5.139 ms | 72 / 168 / 96 MiB |
| 7680 | 6.732 ms | 5.801 ms | 6.376 ms | 6.232 ms | 90 / 210 / 120 MiB |
| 8192 | 7.796 ms | 6.165 ms | 6.689 ms | 6.495 ms | 96 / 224 / 128 MiB |

192×192 通过 30 个布局和哨兵检查，8192 行三路输出 SHA256
一致，CPU FP32 参考相对 L2 为 2.07e−5。8192 行的宽面板
相比原生 ND 节省约 1.30 ms，比原生在线 NZ 少分配 96 MiB。
7680 行原生在线 NZ 更快，实际服务中应核对各种输入形状占比。

### L0A 连续源分形

在 192×192 控制组上加 `-DQKV_CONTIG_A_LOAD=ON`，仅替换 A1→L0A
的 `LoadData2DParams`。原版每个 M 分形一次发射，沿 K 读取，
写入连续目的分形。候选每个 K 分形一次发射，连续读 A1，按
`dstGap = 7` 写入 L0A。满 M tile 的发射次数从每个 K slice
12 次减到 8 次，字节数、矩阵乘顺序和 UB 分配相同。重新跑同一组
布局、精度和编译后的交错性能对照，baseline 用 192×192 原版。

该变体的 30 个布局与哨兵检查也全部通过，8192 行输出哈希
与原生一致。新的同卡交错采样下，6144/7680/8192 的 p50
分别为 5.228→5.146、6.299→6.315、6.921→6.952 ms。
8192 两对的变化方向相反，减少指令发射未带来可复现的时延收益。
低峰值候选保留原版 A1→L0A 搬运。

## TP2 W8A8 混合批的 FP16 投影分派

选择 `additional_config.prefill_qkvz_pad_row=true` 核对 QKVZ，再用
`additional_config.prefill_output_proj_split=true` 核对
GDN 和全注意力的 2048×2048 FP16 输出投影。两个实验可独立开关。
无需重编算子库。输出投影探针跑原生 RowParallelLinear 并在单 rank
用相同形状的回调替代 TP 通信，按 A/B/B/A 计时并检查位模式。

```bash
python3 -m experimental.qkv_matmul_310p_ascendc.probe_dispatch \
  --pad-row --shape 7552 7600 7616 8000 --output "$RESULTS/qkvz-pad.json"
python3 -m experimental.qkv_matmul_310p_ascendc.probe_output_split \
  --rows 7552 7600 7616 7680 8000 8192 --output "$RESULTS/output-split.json"
python3 -m experimental.qkv_matmul_310p_ascendc.probe_output_split \
  --service-dispatch --rows 7552 7600 7616 7680 7824 7848 8000 8064 8192 \
  --output "$RESULTS/output-split-dispatch.json"
```

确认服务命中时，诊断轮设置 `VLLM_ASCEND_310P_DFLASH_STAGE_TRACE`
为需要记录的 step 数，合并 `"dflash_timing_trace":true` 到已有
`--additional-config`。按 rank 与 step 配对
`target_input_begin` 的实际行数、`spec_rows` 和
`target_forward_enqueued` 的 `prefill_projection_hits`。
7600/7616 行的混合批在对应模块均为候选时，每 rank 应有
`qkvz_pad=30`、`gdn_out_split=30`、`attn_out_split=10`。
7824/7848/8000/8064 行只有两个输出投影计数。profile 中可进一步核对 QKVZ 的
GEMM 输入行数为 M+1，以及输出投影出现 4096 和 M−4096 的两次 GEMM，
TP 仍收到一份 M 行结果。正式吞吐轮关闭诊断日志。
