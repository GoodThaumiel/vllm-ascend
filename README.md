# Qwen3.6-35B-A3B · 310P 增量源码安装包

基线为 vLLM-Ascend v0.30.0（`c09d3e20b`），服务代码来自 `qwen36-310p-delta` 的 `933710ffc`。分支根目录就是可安装的增量包。浅克隆包含算子源码与预编译库，无需旧 wheel、完整框架源码或 Git 历史。

## 安装

使用官方 `quay.io/ascend/vllm-ascend:v0.30.0-310p` 镜像，Linux AArch64、Python 3.12、CANN 9.2.1、torch 2.10.0、torch_npu 2.10.0.post7。容器内需要 Git 和 pip。建议在原 vllm-ascend 源码树之外克隆。

```bash
cd /opt
git clone --depth 1 --single-branch --branch qwen36-310p-source \
  https://github.com/GoodThaumiel/vllm-ascend.git qwen36-310p-source
cd qwen36-310p-source
python3 -m pip install --no-deps .
python3 -c 'from importlib import metadata,util; print(metadata.version("qwen36-310p-patch")); print(util.find_spec("vllm_ascend._310p.qwen36_defaults").origin)'
```

应输出 0.2.0 和包含 qwen36_310p_patch_runtime 的路径。重启原来的服务。TP2、MRv1、FP16、W8A8、DFlash/DFlash2 K=1–7，ReplaySSM SD 仍用 `--additional-config '{"replayssm_sd":true}'`。卸载时运行 `python3 -m pip uninstall qwen36-310p-patch` 并重启服务。

基础镜像已装齐依赖时也可以直接执行 `python3 -m pip install .`。推荐加 `--no-deps` 以保留镜像固定的依赖。若镜像通过 PYTHONPATH 暴露了基础源码而隔离构建找不到它，使用 `--no-build-isolation`。

### 更新

```bash
cd /opt/qwen36-310p-source
git pull --ff-only
python3 -m pip install --no-deps --force-reinstall --no-cache-dir .
```

## 从哪里看改动

| 路径 | 作用 |
|---|---|
| [src/vllm_ascend](src/vllm_ascend) | 19 个新增 Python 文件。直接修改 .py，重新安装即可生效。 |
| [patches/vllm_ascend](patches/vllm_ascend) | 40 个已有模块的逐文件 Git diff。每个 .patch 对应一个 .py，构建直接读取这些补丁。 |
| [kernel_src](kernel_src) | 单独列出的 AscendC、Torch 绑定、构建脚本及 310P H/O 的 C++ 接入差异，供源码审查。 |
| [native](native) | 运行时直接使用的原生扩展、CANN vendor 和 11 对绑定及内核库，已经展开。 |
| [backend.py](backend.py) 与 [bootstrap.py](bootstrap.py) | 在临时目录应用补丁，按模块定位改动。未改动的 Python 模块从镜像加载。 |

先看 [默认配置](src/vllm_ascend/_310p/qwen36_defaults.py)、[平台接入](patches/vllm_ascend/platform.py.patch)、[310P runner](patches/vllm_ascend/_310p/model_runner_310p.py.patch)、[DFlash proposer](src/vllm_ascend/_310p/spec_decode/dflash_proposer_310.py)、[ReplaySSM](src/vllm_ascend/_310p/ops/replayssm_sd.py) 和 [GMM](src/vllm_ascend/_310p/ops/prefill_gmm.py)。

安装会校验基础文件与原生库的 SHA-256，避免套用到不同版本。启动前请确保没有其他覆盖 vllm_ascend 的第三方补丁。修改 Python 后重新执行安装命令。pip 不编译 C++，修改 kernel_src 不会自动替换 native 中的二进制。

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

最后一条只装原生库和定位扩展的入口。需要确保启动服务时 Python 也从合入后的仓库导入 vllm_ascend。
