# torchaudio-mars 构建与验证指南（HPCC 栈）

本仓库是 PyTorch [torchaudio](https://github.com/pytorch/audio) 2.4.1 面向 Mars
HTHPCC（hpcc）软件栈的适配版本，编译链为 `nvcc/gnu → cu-bridge(cucc) → htcc`。
本文档描述构建、测试过程与已知边界。



> **Mars 版本**：`torchaudio2.4.1-hpcc3.10.2.6`。

## 环境要求

- Linux x86_64
- HPCC SDK（提供 `htcc`、`tools/cu-bridge`（含 `cmake_hpcc`/`make_hpcc`/`ninja_hpcc` 包装器）
  与 `ffmpeg/`（torio ffmpeg 后端）），路径通过 `HPCC_PATH` 指定
- cmake（≥3.15；**4.x 需 `USE_OPENMP=0`**，见下）、ninja、Python 3.10+（实测 3.12）venv
  + Mars 版 PyTorch
- 构建依赖：`setuptools`、`wheel`、`packaging`
- 可选：sox-14.4.2 源码（离线构建时本地提供，见「sox 说明」）

## 构建

```bash
export HPCC_PATH=/path/to/hpcc
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUCC_CMAKE_ENTRY=2                  # cmake 走 cu-bridge 入口
export CUCC_TARGETS=htcore1000             # cu-bridge 目标架构
export FFMPEG_ROOT=$HPCC_PATH/ffmpeg/      # torio ffmpeg 后端（走 single 路径，不联网）
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export USE_OPENMP=0                        # cmake 4.x 的 FindOpenMP 会对 CUDA 探测
                                           # OpenMP_CUDA，cucc 无法通过 → 关闭 OpenMP
export PATH=$VIRTUAL_ENV/bin:$HPCC_PATH/ffmpeg/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ffmpeg/lib:$HPCC_PATH/ffmpeg/thirdparty/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export MAX_JOBS=32

# 版本后缀：最终 wheel 版本 = version.txt + "+mars<ver>"
export AUDIO_BUILD_HPCC_VERSION="<SDK版本>torch<torch版本>"

# 离线构建：本地 sox 源码目录（跳过 FetchContent 网络下载）
export TORCHAUDIO_SOX_SRC_DIR=/path/to/sox-14.4.2

python setup.py bdist_wheel
# 产物：dist/torchaudio-*.whl（8 个 .so：_torchaudio / _torchaudio_sox /
# libctc_prefix_decoder / libtorchaudio / libtorchaudio_sox / pybind11_prefixctc /
# _torio_ffmpeg / libtorio_ffmpeg）
```

### sox 说明（重要）

- 仓库内 `third_party/sox/` 的 `libsox.so` 是**仅用于链接的 stub**（全部函数返回 -1/NULL），
  运行时调用会段错误。**sox effects 与 sox io 后端需要环境提供真实 `libsox.so`**。
- 真实 libsox：用与头文件同版本的 sox 源码构建（`./configure && make`，取
  `src/.libs/libsox.so.*`，复制/链接为 `libsox.so` 放入 `LD_LIBRARY_PATH` 或
  `torchaudio/lib/`）。官方发行 wheel 同样依赖环境提供 libsox。
- 离线构建时 `TORCHAUDIO_SOX_SRC_DIR` 指向本地 sox 源码目录（标准
  `FETCHCONTENT_SOURCE_DIR_SOX_SRC` 覆盖，跳过 sourceforge 下载）。

## 真卡功能验证

```bash
pip install --no-index --find-links <wheels-dir> dist/torchaudio-*.whl
CUDA_VISIBLE_DEVICES=0 python test_torchaudio_mars.py
```

验证项与判过标准（Mars X201 实测全部通过；sox 项需环境 libsox.so）：

| 项目 | 判过标准 | 实测 |
|---|---|---|
| 扩展加载（libtorchaudio + libctc_prefix_decoder） | 无异常 | PASS |
| CUCTC GPU 解码 vs 纯 torch CTC 贪心参考 | token 序列完全一致 | PASS（2/2 样本一致）|
| wav 往返（save→load） | 采样率一致、max\|diff\| < 1e-4 | 3.0e-8 |
| sox effects（speed/gain） | 采样率 16000→12800、数值有限 | PASS |
| kaldi fbank | 形状 (T,23)、有限 | PASS |
| functional.resample | 形状 (1,8000)、有限 | PASS |

## 已知边界

1. **sox effects / sox io 后端**依赖环境真实 `libsox.so`（仓库内为链接 stub，见上）。
2. **视频解码扩展**（pyav/torchcodec 后端）未构建（构建机无对应依赖）。
3. **OpenMP 关闭构建**：cmake 4.x 下 `USE_OPENMP=0`（FindOpenMP 的 CUDA 探测与
   cucc 不兼容）；CPU kernel 无 OpenMP 并行（torch 侧并行不受影响）。

## 相对上游的主要修改

- `tools/setup_helpers/extension.py`：
  - `CUDA_HOME` → `-DCUDA_TOOLKIT_INCLUDE`（`enable_language(CUDA)` 不会把 CUDA
    include 目录传给 CXX 目标，`TorchAudioHelper.cmake` 依赖该变量）；
  - `TORCHAUDIO_SOX_SRC_DIR` → `-DFETCHCONTENT_SOURCE_DIR_SOX_SRC`（离线构建跳过
    sox 网络下载）。
- 其余为上游 2.4.1 原样代码。