# Qwen3.6 35B-A3B · Ascend 310P3 增量包

目标镜像 `quay.io/ascend/vllm-ascend:v0.30.0-310p`，Linux AArch64、Python 3.12、CANN 9.2.1、torch 2.10.0、torch_npu 2.10.0.post7。使用 vLLM 和 vLLM-Ascend 0.30.0。建议独立容器，不叠加早期 RGDR 插件。

### 从 Git 安装（推荐）

在上述镜像的容器内执行。需要 Git 和 Python 的 wheel 包。浅克隆已经包含算子库，不依赖历史提交和旧 wheel。只安装子目录，仓库根目录的 pip install 会触发完整的 vLLM-Ascend 构建。

```bash
cd /opt
git clone --depth 1 --single-branch --branch qwen36-310p-delta \
  https://github.com/GoodThaumiel/vllm-ascend.git qwen36-310p-delta
python3 -m pip install --no-build-isolation --no-deps --no-cache-dir --force-reinstall \
  ./qwen36-310p-delta/packaging/qwen36_310p

python3 - <<'PYTHON'
from importlib import metadata, util
print("patch", metadata.version("qwen36-310p-patch"))
for name in ("vllm_ascend", "vllm_ascend._310p.qwen36_defaults", "vllm_ascend.vllm_ascend_C"):
    path = util.find_spec(name).origin
    print(name, path)
    assert ("qwen36_310p_patch_runtime" in path) == (name != "vllm_ascend")
PYTHON
```

在克隆目录外启动原来的服务，避免当前工作目录遮蔽镜像里的基础包。更新时在 /opt 执行 `git -C qwen36-310p-delta pull --ff-only`，再执行同一安装命令并重启服务。

若将源码合入自己的 0.30.0 仓库，可用 `git diff c09d3e20b9c45c80b34ae3781440d90904a44023 HEAD -- vllm_ascend` 导出增量。深度为 1 的克隆先在分支仓库执行 `git fetch --depth=1 https://github.com/vllm-project/vllm-ascend.git refs/tags/v0.30.0:refs/tags/v0.30.0` 取得基线。合入后确保 Python 解析到合入后的源码，并给上面的 pip 命令加 `--config-settings=native-only=1` 即可只安装原生扩展和配套算子。新增服务模块时同步更新 `modules.txt`。

### 使用预组装 wheel

在交付目录用下面第一条命令即可。已安装的同名 0.1.0 会升级。重启服务后生效。

```bash
python3 -m pip install --no-index --no-deps ./qwen36_310p_patch-0.2.0-cp312-cp312-linux_aarch64.whl
python3 -c 'import vllm_ascend, importlib.util as u; print(vllm_ascend.__file__); print(u.find_spec("vllm_ascend._310p.qwen36_defaults").origin)'
```

第一条路径应为基础镜像，第二条路径应包含 `qwen36_310p_patch_runtime`。卸载用 `python3 -m pip uninstall qwen36-310p-patch` 并重启。此前的 vllm serve 命令不变。TP2/PP1/DP1、FP16、MRv1、W8A8，DFlash/DFlash2 使用 method=dflash，K=1–7。ReplaySSM SD 继续按需添加 `--additional-config '{"replayssm_sd":true}'`，prefix caching 配合 Mamba align。模型、批量、形状和采样条件仍决定各条路径能否命中。

### 合入代码

只审查 `qwen36-310p-v0.30.0.patch`。它基于 vLLM-Ascend 官方标签 v0.30.0（c09d3e20b），仅包含服务 Python 改动。可在干净的正式版源码目录执行下面命令，PATCH_DIR 为解压后的增量包绝对路径。源码合入后仅装算子库，保留自己的 Python 路径。安装前确认该 checkout 是当前 Python 导入的 vllm_ascend，先卸载同名完整 wheel。首次安装在继续编辑前完成，构建会校验文件内容。

```bash
git apply --check "$PATCH_DIR/qwen36-310p-v0.30.0.patch"
git apply "$PATCH_DIR/qwen36-310p-v0.30.0.patch"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python3 -m pip install --no-index --no-cache-dir --no-deps --no-build-isolation --config-settings=native-only=1 "$PATCH_DIR"
```

### 从增量包安装

在未合入改动的正式版镜像，也可以直接在解压后的增量包目录运行 `python3 -m pip install --no-build-isolation --no-deps --no-cache-dir .`。需要 Git 和 Python wheel 包。构建只在临时目录对变更文件应用补丁，检查修改前后的 SHA-256，基础代码有差异时停止。预组装 wheel 只带改动和新增的完整模块，安装时无需 Git，按精确模块名导入，不覆盖基础安装目录。它不会检查本地源码差异，会优先使用包内同名模块。

两种安装都复用 0.1.0 中的 310P 编译产物，包括 11 对 AscendC 绑定与内核、vllm_ascend_C 及配套 CANN vendor 目录（含旧版 GDN H/O）。安装时不重新编译。CANN vendor 保留运行时所需的随包文件，独立 AscendC 开发工程不参与合入。仅应用 Python 补丁无法提供这些算子。旧版实验、910B 专用改动、单请求强制回放和显存探针不在本包内。


### 维护者重新打包

在增量分支源码根目录执行 `python3 packaging/qwen36_310p/release.py /path/to/qwen36_310p_patch-0.1.0-cp312-cp312-linux_aarch64.whl /path/to/dist`。需要有正式版基线提交和已提交的 Python 改动。脚本检查旧 wheel 的 SHA-256，只提取原生扩展、vendor 及算子包，Python 差异由 Git 生成。pip 安装入口为生成的压缩包或其解压目录，仓库根目录仍是上游工程。
