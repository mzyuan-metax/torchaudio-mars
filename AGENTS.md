# torchaudio-mars 构建与验证指南（HPCC 栈）

本仓库是 PyTorch [torchaudio](https://github.com/pytorch/audio) 2.4.1 面向 Mars
HTHPCC（hpcc）软件栈的适配版本，编译链为 `nvcc/gnu → cu-bridge(cucc) → htcc`。
本文档描述构建、测试过程与已知边界。

> **Mars 版本**：`torchaudio2.4.1-hpcc3.10.2.6`。
> 目标栈：htcore1000（cu-bridge `CUCC_TARGETS`）；分支布局：`main`（上游
> main 基线+适配优化）+ `2.4.1`（版本分支，与 main 同树 `2f24c4a`/tree
> `f9752c4`，2026-12-25 双检出对齐记录证据）。

## 1. 仓库概述

- 上游基线：pytorch/audio tag 2.4.1（BSD-2-Clause）；移植产物 = 上游树 +
  `tools/setup_helpers/extension.py` 2 处构建辅助改动 + `mars/` 目录；
- wheel：`torchaudio-2.4.1+mars<SDK>torch<torch_ver>-cp312-...whl`（8 个 .so +
  独立 torio 包）；版本后缀由 `AUDIO_BUILD_HPCC_VERSION` 注入；
- 验证环境：Mars GPU 真机（GPU1 钉卡）+ fa-venv（torch 2.13 线 mars 构建）。

## 2. 迁移规则与工具

- 符号转换/迁移规则：见本地技能 `mars-hpcc-convert`（本仓为**上游源码直移 +
  构建适配**路线，无批量符号替换——仅 2 处构建脚本改动）；
- 离线真卡编译运行方法论：`mars-hpcc-offline-build`；
- 项目专属约定（sox stub 陷阱、CUCTC 对拍口径）：`mars-hpcc-torchaudio`；
- 发布规范与红线：`mars-hpcc-github`；审计门禁：`mars-hpcc-audit`。

## 3. 目录结构

- 上游源码树原样（src/ test/ third_party/ tools/ cmake/ docs/ examples/ 等）；
- `mars/`：移植新增全部文件（README/QUICK_START/ENV/PERF/PROMPT/docs/reports/
  benchmarks/samples/tests/scripts/requirements.txt）——见 `mars/README.md`；
- `test_torchaudio_mars.py`：存档真卡验证脚本（6 项判据，随仓存档）；
- `hpcc_tools/build_and_run.sh`：参数化构建入口。

## 4. 构建指南

完整环境变量与步骤见 `mars/QUICK_START.md` §1（此处摘要）：

```bash
export HPCC_PATH=/opt/hpcc
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUCC_CMAKE_ENTRY=2                  # cmake 走 cu-bridge 入口
export CUCC_TARGETS=htcore1000             # cu-bridge 目标架构
export FFMPEG_ROOT=$HPCC_PATH/ffmpeg/      # torio ffmpeg 后端（single 路径）
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export USE_OPENMP=0                        # cmake 4.x 必须（FindOpenMP CUDA 探测与 cucc 不兼容）
export PATH=$VIRTUAL_ENV/bin:$HPCC_PATH/ffmpeg/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ffmpeg/lib:$HPCC_PATH/ffmpeg/thirdparty/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export MAX_JOBS=32
export AUDIO_BUILD_HPCC_VERSION="<SDK版本>torch<torch版本>"
export TORCHAUDIO_SOX_SRC_DIR=/path/to/sox-14.4.2   # 离线必须
python setup.py bdist_wheel
```

- 产物 8 个 .so：`_torchaudio` / `_torchaudio_sox` / `libctc_prefix_decoder` /
  `libtorchaudio` / `libtorchaudio_sox` / `pybind11_prefixctc` / `_torio_ffmpeg` /
  `libtorio_ffmpeg`（后两个在独立 torio 包 `torio/lib/`）；
- 资源提示：CPU 密集构建 `taskset -c 0-7 nice -n 10` 限核降优先级（共享机纪律）；
  `MAX_JOBS=32`。

### sox 说明（重要）

- 仓库内 `third_party/sox/` 的 `libsox.so` 是**仅用于链接的 stub**（全部函数返回
  -1/NULL），运行时调用会段错误。**sox effects 与 sox io 后端需要环境提供真实
  `libsox.so`**（与头文件同版本的 sox 源码 `./configure && make`，取
  `src/.libs/libsox.so.*`）。官方发行 wheel 同样依赖环境 libsox。
- 真实 libsox 判据（行为探测）：gain -6dB 效应幅值比 ≈0.5 且输出有限（stub
  会异常/异常值）——`mars/tests/test_env_probe.py` 固化此判据。
- 本环境 sox 构建格式面：无 FLAC/all.h、无 lame/lame.h → sox 后端 flac/mp3
  不可用（wav/aiff/voc 等内建格式正常）；torio ffmpeg 路径 flac/aac/vorbis
  可用、mp3 编码器缺失。
- 离线构建 `TORCHAUDIO_SOX_SRC_DIR` 指向本地 sox 源码目录（标准
  `FETCHCONTENT_SOURCE_DIR_SOX_SRC` 覆盖，跳过 sourceforge 下载）。

## 5. 已知问题与规避

详见 `mars/docs/KNOWN-ISSUES.md`（KI-TA-01…13，现象→根因→规避→状态）。摘要：

| # | 问题 | 规避 |
|---|---|---|
| 01 | sox 链接 stub 段错误 | 环境真实 libsox.so（env_mars.sh 自动探测） |
| 02 | torio ffmpeg 扩展初始化失败（xcb 库） | LD_LIBRARY_PATH 加 SDK ffmpeg lib + xcb 库目录 |
| 03 | libhtomp.so 运行解析失败（非交互 shell） | LD_LIBRARY_PATH 加 hgpu_llvm/lib |
| 04 | sox flac/mp3、ffmpeg mp3 编码面缺失 | flac/aac/ogg 走 torio；mp3 待深挖 |
| 05 | 平台 torch 无 CPU LAPACK（linalg 族不可用） | 平台约束，无规避（GPU eig 需 MAGMA 同缺） |
| 12 | CUCTC nbest>1 上游缺陷（假设不足时 IndexError） | nbest=1 推荐口径；不修上游（移植保真） |
| 13 | griffinlim 重建保真低（形状/一致性正常） | 高保真需求用 inverse_spectrogram |

## 6. 验证状态

### 6.1 存档脚本（test_torchaudio_mars.py，6 项）

Mars GPU 实测全部通过（sox 项需环境真实 libsox.so）：

| 项目 | 判过标准 | 实测 |
|---|---|---|
| 扩展加载（libtorchaudio + libctc_prefix_decoder） | 无异常 | PASS |
| CUCTC GPU 解码 vs 纯 torch CTC 贪心参考 | token 序列完全一致 | PASS（2/2 样本一致）|
| wav 往返（save→load） | 采样率一致、max\|diff\| < 1e-4 | 3.0e-8（sox 后端）/ 1.5e-5（ffmpeg 后端 s16）|
| sox effects（speed/gain） | 采样率 16000→12800、数值有限 | PASS |
| kaldi fbank | 形状 (T,23)、有限 | PASS |
| functional.resample | 形状 (1,8000)、有限 | PASS |

### 6.2 测试覆盖明细（mars/tests/ 闭环，2026-12-25 真机实跑）

**Runner 可复现确认（§5A 门禁）**：`mars/tests/run_all.sh` 写完/改动后实跑
8 轮迭代，最终轮（run 8）**overall PASS**，各模块 rc=0：

| 模块 | 结果 | 说明 |
|---|---|---|
| test_env_probe.py | 9 pass / 0 fail / 1 skip | skip=GPU 可见性（探针 CPU 模式设计，CUCTC 模块覆盖）|
| test_cuctc.py | **10 pass / 0 fail / 0 skip** | CUCTC GPU 解码 9 类用例（GPU1，flock 排队）|
| test_io.py | 13 pass / 0 fail / 0 skip | wav 双后端/切片/多声道/torio flac·aac·ogg/StreamReader/mp3 面探测 |
| test_sox_effects.py | 9 pass / 0 fail / 0 skip | speed/gain/reverse/链/多声道/文件路径/错误面（真实 libsox）|
| test_ops_cpu.py | 51 pass / 0 fail / 5 skip | skip=linalg 族 5 项（平台 LAPACK 约束）|
| test_api_surface.py | 118 pass / 0 fail / 65 skip / 6 gap | API 面 189 项清点分级 |
| bench_cuctc.py | pass（数据收集型）| CUCTC 吞吐基准 5 shape（TA_BENCH=1）|

四态清单：`mars/reports/ops-coverage.md`（算子 61/66=92.4%）、
`mars/reports/api-coverage.md`（函数 API 118/124=95.2%）。
复现入口：`bash mars/tests/run_all.sh`（TA_BENCH=1 追加基准）；
上游套件子集：`bash mars/tests/run_upstream.sh`。

### 6.3 上游测试套件子集真机实证（run_upstream.sh，2026-12-25）

环境：fa-venv + pytest 9.2.0/expecttest/parameterized（离线 wheelhouse）+
sox CLI oracle（fa-offline 构建产物）+ 完整 LD_LIBRARY_PATH（含 xcb）。

| 模块 | 通过 | 失败 | 跳过 | 失败归因 |
|---|---|---|---|---|
| functional_cpu | 655 | 50 | 1 xf | 26 LAPACK + 24 apply_codec（编码面）|
| autograd_cpu | 47 | 9 | — | LAPACK（rtf/mvdr/frechet 反向）|
| kaldi_compatibility_cpu | — | — | 2 | kaldi 二进制 oracle 缺失 |
| batch_consistency | 74 | 18 | — | LAPACK（rtf_power 族）|
| compliance | 2 | — | 1244 | kaldi oracle + CUDA 类 |
| transforms | 410 | 30 | 432 | 30 全部 LAPACK（mvdr/rtf/inverse_melscale）|
| models/decoder（CPU）| — | — | 24 | flashlight-text + CUDA 类 |
| sox_effect（sox CLI oracle）| **322** | 8 | — | 8 = sox flac/vorbis 格式库缺口 |
| io | **617** | — | 41 | — |
| backend | 250 | 2266 | 2031 | 2144 soundfile 缺失 + ~122 sox 格式面 |
| utils | 11 | — | — | — |
| functional_cuda（GPU1）| 723 | 26 | 1 xf | 6 rtf_evd linalg + 20 GPU 严格容差（lfilter/convolve/preemp assertEqual，GPU-CPU 相对差 1e-4~1e-3）|
| autograd_cuda（GPU1）| 55 | 1 | — | MAGMA（eig）|
| kaldi_compatibility_cuda | — | — | 2 | kaldi oracle |
| **cuda_ctc_decoder_test（GPU1）** | **3** | — | — | 上游 CUCTC GPU 解码测试全过 |

**合计通过 3169 项**；失败 2408 项全部归因：soundfile 依赖缺失（2144）、
平台 LAPACK/MAGMA（89）、编码面/sox 格式库（~154）、GPU 严格容差断言（20）、
其余为 skip 类环境约束。**零项归因于 Mars 移植代码缺陷**。

### 6.4 性能基准（mars/PERF.md）

CUCTC GPU 解码吞吐绝对值（GPU1 钉卡，beam=5/nbest=1，中位延迟）：峰值
73,004 frames/s @ (B=8,T=1024,vocab=512)；单条长序列 (1,4096,512) 4,012
frames/s（bitonic 内核 batch 并行度主导）。两轮独立测量差 <10%。SDK 算子库
无 CTC 解码同口径基线 → 记绝对值 + 条件（§6A.15）。原始数据：
`mars/benchmarks/results/cuctc_throughput_2026-12-25.txt`。

### 6.5 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-25 | 全树红线（推送前） | torchaudio-mars main+2.4.1 全树 | 见下方「审计结论」 | — | audit.sh 门禁实跑 |

**审计结论**：audit.sh 全树模式实跑（2026-12-25）：禁串/CI/运维/README
型号/README SDK 版本均无命中；X 系型号全树检查命中 2 处（旧 AGENTS.md
验证表的 X 系型号字样 + 测试 harness 注释中的型号示例字面量），均整改为
泛称 "Mars GPU" / 去字面量化后复扫通过（§0.6 全树零出现；整改记录见
`mars/docs/PORT-HISTORY.md`）。误报定性：无（2 处均为真命中）。

## 7. 已知限制/边界

1. **sox effects / sox io 后端**依赖环境真实 `libsox.so`（仓内为链接 stub）；
   本环境 sox 构建无 flac/mp3/vorbis 格式库（torio 路径 flac/aac/ogg 可用）；
2. **视频解码扩展**（pyav/torchcodec 后端）未构建（构建机无对应依赖）；
3. **OpenMP 关闭构建**：CPU kernel 无 OpenMP 并行（torch 侧并行不受影响）；
4. **linalg 族不可用**：frechet_distance/rtf_evd/rtf_power/mvdr_weights_*
   （平台 torch CPU 无 LAPACK；GPU eig 需 MAGMA，构建未含）；
5. **mp3 编码不可用**（SDK ffmpeg 无 libmp3lame）；
6. **CUCTC nbest>1 上游缺陷**：有效假设数 < nbest 时 IndexError（nbest=1
   推荐口径）；
7. **griffinlim 重建保真低**（形状/batch 一致性正常；高保真用
   inverse_spectrogram）；
8. **datasets/pipelines/kaldi_io/utils.download** 需网络或 kaldi 资产
   （离线环境未实测）；
9. **GPU 严格容差面**：lfilter/convolve(1D)/preemp-deemp 的 GPU 路径与 CPU
   参考相对差 1e-4~1e-3（上游 assertEqual 级测试不过；fftconvolve/batch
   路径一致）——调用方对精度敏感场景需知悉。

## 8. 相关技能

- `mars-hpcc-torchaudio`（项目专属：sox stub/CUCTC 对拍/构建口径）
- `mars-hpcc-offline-build`（离线真卡编译运行底座）
- `mars-hpcc-github`（目录/README/测试报告/发布规范）
- `mars-hpcc-audit`（红线审计门禁）
- `mars-hpcc-convert`（迁移规则背景；本仓为直移+构建适配路线）
