# Qwen3.6-35B-A3B · 310P 纯源码增量包

基线为 vLLM-Ascend v0.30.0（`c09d3e20b`），Python 改动来自 `933710ffc`，算子源码来自 `2bd0efc0c`。仓库只提交源码、补丁和构建文件。pip 在容器内编译，生成的 wheel 才包含运行所需的动态库。普通安装不会改写镜像里的 vllm-ascend 源文件。

## 在基础镜像里安装

使用 `quay.io/ascend/vllm-ascend:v0.30.0-310p`，Linux AArch64、Python 3.12、CANN 9.2.1、torch 2.10.0、torch_npu 2.10.0.post7。在容器中执行以下命令。已经拿到源码 ZIP 时直接进入解压后的目录，执行最后一行即可。

```bash
cd /opt
git clone --depth 1 --single-branch --branch qwen36-310p-source-build \
  https://github.com/GoodThaumiel/vllm-ascend.git qwen36-310p-source-build
cd qwen36-310p-source-build
python3 -m pip install -v --no-deps --no-cache-dir .
```

也支持 `python3 -m pip install .`。上面的参数可以显示编译进度并保留镜像固定的依赖。构建默认使用一个并行任务。资源充足时可在命令前加 `MAX_JOBS=2`。若临时盘容量有限，可将 `TMPDIR` 指向有充足剩余空间且允许执行文件的目录。

安装后重启服务。原有的 TP2、MRv1、FP16、W8A8、DFlash/DFlash2 K=1–7 配置不变。每次都编译 ReplaySSM SD，运行时按需传入 `--additional-config '{"replayssm_sd":true}'`。卸载用 `python3 -m pip uninstall qwen36-310p-patch`，再重启服务。请避免和其他覆盖同一批模块的补丁混用。

更新源码后在补丁根目录执行

```bash
git pull --ff-only
python3 -m pip install -v --no-deps --force-reinstall --no-cache-dir .
```

## 从哪里看改动

| 路径 | 作用 |
|---|---|
| [src/vllm_ascend](src/vllm_ascend) | 19 个新增 Python 模块 |
| [patches/vllm_ascend](patches/vllm_ascend) | 40 个已有模块的逐文件 Git diff |
| [kernel_src](kernel_src) | 独立 AscendC 工程、Torch 绑定、310P GDN H/O 迁移源码与构建脚本 |
| [backend.py](backend.py)、[native_build.py](native_build.py) | 校验官方源码，在临时目录应用增量，构建并打包 |
| [bootstrap.py](bootstrap.py) | 按模块加载补丁，未改动的 Python 模块仍由镜像提供 |

先看 [默认配置](src/vllm_ascend/_310p/qwen36_defaults.py)、[平台接入](patches/vllm_ascend/platform.py.patch)、[310P runner](patches/vllm_ascend/_310p/model_runner_310p.py.patch)、[DFlash proposer](src/vllm_ascend/_310p/spec_decode/dflash_proposer_310.py)、[ReplaySSM](src/vllm_ascend/_310p/ops/replayssm_sd.py) 和 [GMM](src/vllm_ascend/_310p/ops/prefill_gmm.py)。

## 编译依赖和产物

- 独立工程按 `mixed192-serve` 配置编译 10 组库，另编译 1 组 ReplaySSM SD 库。每组包含一个 Torch 绑定及一个内核，内核放在绑定旁边的 `lib/`，构建时检查 `$ORIGIN/lib`。
- GDN H/O 复用基础镜像的 CMake、`csrc` 与 CATLASS。在临时副本中应用 3 个 C++/构建补丁并加入 H/O 源码，重编 310P 的 6 个 ACLNN 算子及 `vllm_ascend_C`。可以命中镜像内的 Protobuf 依赖缓存。不会复用旧的算子构建缓存。
- 需要完整的 0.30.0 基础源码树和 CANN 开发工具。默认查找安装的 vllm-ascend 源码及 `/vllm-workspace/vllm-ascend`。镜像布局不同时可指定 `VLLM_ASCEND_SRC` 指向干净的 v0.30.0 源码根目录（包含 `.gitmodules`、CATLASS 和上游编译依赖）。GMM 使用 `ASCEND_HOME_PATH` 下的 CANN 9.2.1 算子源码。精简的 runtime 镜像可能缺少这些文件。
- 源码包可以脱离 Git 历史安装，仍需 Git 命令来应用补丁。依赖已齐全的官方镜像内可加 `--no-index` 离线安装。若基础包仅通过自定义 `PYTHONPATH` 暴露，可加 `--no-build-isolation`。
- 安装后 `python3 -m pip show -f qwen36-310p-patch` 可查看 0.3.0 版本及已安装的库。修改源码后重新安装即可。

## 将 Python 改动合入自己的仓库

在本包目录里设置 BASE 为干净的 v0.30.0 仓库绝对路径。仅在确实需要改动自己源码时执行，不属于常规安装步骤。先卸载已有的同名 patch，避免遮住合入后的代码。

```bash
set -e
: "${BASE:?请设置 BASE}"
KIT="$PWD"
test -z "$(git -C "$BASE" status --porcelain -- vllm_ascend)"
mapfile -d '' diffs < <(find "$KIT/patches" -type f -name '*.patch' -print0)
git -C "$BASE" apply --check --recount "${diffs[@]}"
git -C "$BASE" apply --recount "${diffs[@]}"
cp -R "$KIT/src/vllm_ascend/." "$BASE/vllm_ascend/"
PYTHONPATH="$BASE${PYTHONPATH:+:$PYTHONPATH}" python3 -m pip install --no-build-isolation --no-deps --no-cache-dir --force-reinstall --config-settings=native-only=1 .
```

最后一条仍编译全部算子，仅安装原生库和定位扩展的入口。需要确保启动服务时 Python 也从合入后的仓库导入 vllm_ascend。
