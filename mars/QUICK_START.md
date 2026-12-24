# QUICK_START — torchaudio-mars 编译 / 验证 / 运行

根目录 README 的「编译」「验证」「运行」三节只保留代码块；完整步骤、环境
与注意事项收录于此。环境事实快照见 `ENV.md`。

## 1. 编译（离线真卡机）

### 1.1 前置

- HPCC SDK（`/opt/hpcc`：`htcc`、`tools/cu-bridge`（含 `cmake_hpcc`/`make_hpcc`/
  `ninja_hpcc` 包装器）、`ffmpeg/`（torio ffmpeg 后端））；
- cmake ≥3.15（**4.x 需 `USE_OPENMP=0`**，FindOpenMP 的 CUDA 探测与 cucc 不兼容）、
  ninja；
- Python 3.12 venv + Mars 版 PyTorch（基线 torch 2.13 线）；
- 构建依赖：setuptools、wheel、packaging；
- 离线 sox 源码（sox-14.4.2，构建时 `TORCHAUDIO_SOX_SRC_DIR` 指向本地目录，
  跳过 FetchContent 网络下载）。

### 1.2 构建环境（全量）

```bash
export HPCC_PATH=/opt/hpcc
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUCC_CMAKE_ENTRY=2                  # cmake 走 cu-bridge 入口
export CUCC_TARGETS=htcore1000             # cu-bridge 目标架构
export FFMPEG_ROOT=$HPCC_PATH/ffmpeg/      # torio ffmpeg 后端（single 路径，不联网）
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export USE_OPENMP=0                        # cmake 4.x 必须
export PATH=$VIRTUAL_ENV/bin:$HPCC_PATH/ffmpeg/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ffmpeg/lib:$HPCC_PATH/ffmpeg/thirdparty/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export MAX_JOBS=32
export AUDIO_BUILD_HPCC_VERSION="<SDK版本>torch<torch版本>"   # wheel 版本后缀
export TORCHAUDIO_SOX_SRC_DIR=/path/to/sox-14.4.2             # 离线必须
```

### 1.3 构建与产物

```bash
python setup.py bdist_wheel
# 产物 dist/torchaudio-*.whl，含 8 个 .so：
#   _torchaudio / _torchaudio_sox / libctc_prefix_decoder / libtorchaudio /
#   libtorchaudio_sox / pybind11_prefixctc / _torio_ffmpeg / libtorio_ffmpeg
# 另有独立 torio Python 包（torio/lib/_torio_ffmpeg.so + libtorio_ffmpeg.so）
```

辅助脚本 `hpcc_tools/build_and_run.sh`（参数化构建入口，默认 `install`）。

### 1.4 安装

```bash
pip install --no-index --find-links <wheels-dir> dist/torchaudio-*.whl
```

## 2. 运行环境（关键——三件运行时依赖）

torchaudio-mars 运行时除 torch 外依赖环境提供：

1. **真实 `libsox.so`**：仓库 `third_party/sox/` 内为**仅链接 stub**（全函数返回
   -1/NULL，运行时调用段错误）。sox effects 与 sox io 后端需环境真实库：用与
   头文件同版本的 sox 源码 `./configure && make`，取 `src/.libs/libsox.so.*`
   置入 `LD_LIBRARY_PATH`（或复制为 `torchaudio/lib/libsox.so`）。官方发行
   wheel 同样依赖环境 libsox。
2. **SDK ffmpeg 库 + xcb 库**：torio ffmpeg 后端（`_torio_ffmpeg.so`）链接
   SDK `libav*.so.58/56/7` 等，且经 libavdevice 依赖 `libxcb-shm.so.0` 等
   xcb 库——缺失则 `Failed to initialize FFmpeg extension`。需
   `$HPCC_PATH/ffmpeg/lib` 与 xcb 库目录在 `LD_LIBRARY_PATH`。
3. **libhtomp.so**：位于 `$HPCC_PATH/htgpu_llvm/lib`，非交互 shell 不读
   profile.d 时须显式加入 `LD_LIBRARY_PATH`（`mars/tests/env_mars.sh` 已固化）。

一键环境（测试/运行前 source）：

```bash
source mars/tests/env_mars.sh
```

## 3. 验证

### 3.1 一键功能测试（mars/tests 闭环）

```bash
bash mars/tests/run_all.sh              # CPU + GPU1，flock 排队
TA_BENCH=1 bash mars/tests/run_all.sh   # 追加 CUCTC 吞吐基准
```

模块：env 探针 / CUCTC GPU 解码对拍（GPU）/ IO / sox effects / CPU 算子 /
API 面清点。结果与 SUMMARY 落 `mars/tests/last_run/`（不入库）。

### 3.2 存档验证脚本

```bash
CUDA_VISIBLE_DEVICES=1 python test_torchaudio_mars.py   # 6 项存档判据
```

### 3.3 上游测试套件子集

```bash
bash mars/tests/run_upstream.sh                    # CPU 子集
TA_UPSTREAM_GPU=1 bash mars/tests/run_upstream.sh  # 追加 GPU 子集
```

需 venv 内有 pytest/expecttest/parameterized（`requirements-test.txt`，离线
`pip install --no-index --find-links <wheelhouse>`）。环境受限跳过（kaldi
二进制 oracle、soundfile 后端等）如实计入 skipped。

## 4. 运行（Demo）

```bash
source mars/tests/env_mars.sh
python mars/samples/cuctc_gpu_decode_demo/run_demo.py
```

案例清单与说明见 `mars/samples/README.md`。

## 5. 排错速查

| 现象 | 根因 | 处置 |
|---|---|---|
| `libhtomp.so: cannot open shared object file` | 非交互 shell 无 LD_LIBRARY_PATH | source `mars/tests/env_mars.sh` |
| `Failed to initialize FFmpeg extension` | SDK ffmpeg 库/xcb 库不在搜索路径 | env_mars.sh 已含；核对 `$HPCC_PATH/ffmpeg/lib` 与 xcb 目录 |
| sox 效应段错误/异常 | 加载到链接 stub libsox | 环境真实 libsox 置入 LD_LIBRARY_PATH（env_mars.sh 自动探测） |
| `Couldn't find appropriate backend` | ffmpeg 库缺失致 torio 不可用，回落 no-backend | 同上 |
| `torch.linalg ... requires LAPACK` | 平台 torch CPU 构建无 LAPACK | 平台约束；rtf/mvdr/frechet 族不可用（见 KNOWN-ISSUES） |
| cmake 4.x OpenMP 报错 | FindOpenMP CUDA 探测与 cucc 不兼容 | `USE_OPENMP=0` |
