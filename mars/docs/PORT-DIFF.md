# PORT-DIFF — 相对上游（pytorch/audio 2.4.1）的差异清单

> 人可读的移植差异复盘。原则：**上游源码树原样保留**，移植新增全部收敛在
> `mars/` 目录与下述构建辅助脚本的 2 处改动；其余为上游 2.4.1 原样代码。

## 1. 源码级改动（仅 2 处，均在 `tools/setup_helpers/extension.py`）

| # | 改动 | 原因 |
|---|---|---|
| 1 | `CUDA_HOME` → 显式传 `-DCUDA_TOOLKIT_INCLUDE={CUDA_HOME}/include` | `enable_language(CUDA)` 不会把 CUDA include 目录传给 CXX 目标，而 `TorchAudioHelper.cmake` 依赖该变量定位头文件 |
| 2 | 新增 `TORCHAUDIO_SOX_SRC_DIR` 环境变量 → `-DFETCHCONTENT_SOURCE_DIR_SOX_SRC` | 离线构建跳过 sox 的 FetchContent 网络下载（标准覆盖变量，指向本地 sox-14.4.2 源码） |

## 2. 构建系统适配点（环境变量层面，无源码改动）

| 项 | 口径 | 原因 |
|---|---|---|
| `USE_OPENMP=0` | cmake 4.x 下必须 | FindOpenMP 的 `OpenMP_CUDA` 探测与 cucc 不兼容；CPU kernel 无 OpenMP 并行（torch 侧并行不受影响） |
| `CUCC_CMAKE_ENTRY=2` / `CUCC_TARGETS=htcore1000` | cu-bridge cmake 入口与目标架构 | 编译链 `nvcc/gnu → cu-bridge(cucc) → htcc` |
| `FFMPEG_ROOT=$HPCC_PATH/ffmpeg/` | torio ffmpeg 后端走 single 路径 | 不联网；链接 SDK libav*（58/56/7 系列） |
| `AUDIO_BUILD_HPCC_VERSION` | wheel 版本后缀 `<SDK>torch<torch_ver>` | 发布版本标识（AGENTS.md §1 承载） |
| `CUDA_HOME=$HPCC_PATH/tools/cu-bridge` | cu-bridge 本尊目录 | 驱动依赖自身目录定位 conf.json，不可软链中转 |

## 3. sox 链接 stub 与运行时真实库（重要适配结论）

- 仓库 `third_party/sox/` 的 `libsox.so` 是**仅用于链接的 stub**（全部函数返回
  -1/NULL）——运行时调用会段错误。`libtorchaudio_sox.so` 链接它完成编译，
  **运行必须环境提供真实 `libsox.so`**（与头文件同版本的 sox 源码
  `./configure && make`，取 `src/.libs/libsox.so.*`）。官方发行 wheel 同样
  依赖环境 libsox——非移植缺口，是 sox 生态的通用分发约定。
- 本环境真实库口径：sox-14.4.2 源码构建产物（`src/.libs/libsox.so.3.0.0`，
  SONAME `libsox.so.3`）；已置入 `torchaudio/lib/libsox.so`（md5 与构建产物
  一致）并经 `LD_LIBRARY_PATH` 可达。`mars/tests/env_mars.sh` 自动探测。
- 真实库格式面受 sox 构建配置限制：本环境 sox 构建**无 FLAC/all.h、无
  lame/lame.h** → sox 后端 flac/mp3 格式不可用（wav/aiff/voc 等内建格式正常）；
  torio ffmpeg 路径 flac/aac/vorbis 可用、mp3 编码器缺失（SDK ffmpeg 无
  libmp3lame）。详见 KNOWN-ISSUES。

## 4. CUCTC GPU 解码（本项目核心验证面）

- `libctc_prefix_decoder`（USE_HPCC bitonic 内核路径）经 cu-bridge 编译链构建，
  真卡验证口径：**GPU 解码 token 序列 vs 纯 torch CTC 贪心参考完全一致**
  （存档脚本 2/2 样本；mars/tests/test_cuctc.py 扩展至 9 类用例：回归基线/
  最小词表/结构化多 batch/全 blank/变长/重复 token 合并/nbest 序/长序列/
  blank_skip_threshold 鲁棒性）。
- CPU 参考解码器 `ctc_decoder` 依赖 flashlight-text 包（环境未提供）→ 对拍
  参考为纯 torch 贪心实现（与存档口径一致）。
- 吞吐基准见 `mars/PERF.md` 与 `mars/benchmarks/results/`（SDK 算子库无同口径
  对照项，记绝对值 + 测量条件）。

## 5. 运行时环境适配点（非源码，部署/测试口径）

| 项 | 口径 |
|---|---|
| `libhtomp.so` 运行解析 | 实在 `$HPCC_PATH/htgpu_llvm/lib`；非交互 shell 不读 profile.d → 须显式 LD_LIBRARY_PATH（env_mars.sh 固化） |
| torio ffmpeg 扩展初始化 | `_torio_ffmpeg.so` 经 libavdevice 依赖 `libxcb-shm.so.0` 等 xcb 库 → SDK ffmpeg lib + xcb 库目录须在 LD_LIBRARY_PATH（缺失症状：`Failed to initialize FFmpeg extension`） |
| wheel RUNPATH | 构建产物 RUNPATH 指向构建机 SDK 绝对路径（`/opt/hpcc/lib`、`/opt/hpcc/htgpu_llvm/lib`）——同机运行可用；异机部署须 LD_LIBRARY_PATH 兜底 |
| sox CLI oracle | 上游 sox_effect 测试以 sox 命令行作 oracle 对拍；环境 sox-14.4.2 构建产物 `src/sox` 补入 PATH 后可跑（env_mars.sh 自动探测） |

## 6. 未构建/裁剪面（如实记录）

- 视频解码扩展（pyav/torchcodec 后端）：构建机无对应依赖，未构建。
- soundfile 后端：环境无 libsndfile 且无离线 wheel，不可用。
- OpenMP：关闭构建（见 §2）。
