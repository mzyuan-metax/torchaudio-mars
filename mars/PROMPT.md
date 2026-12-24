# PROMPT — torchaudio-mars 移植/维护完整提示词

> 根目录 README「提示词」节的完整版（结构化文档，非技能）。约束：输出文本
> 不得含厂商标识/GPU 型号/SDK 版本号（README 口径）；本文件属 mars/ 目录，
> 可含技术口径。

## 环境检测

```text
检测 Mars HTHPCC 环境：HPCC_PATH（默认 /opt/hpcc）存在性、htcc 可用性、
GPU 数量与空闲状态（ht-smi Process 段）、Python venv 与 torch 版本、
SDK ffmpeg 目录结构、sox 真实库可用性（libsox.so 行为探测）。
HPCC_PATH 必须先于 import torch 导出。
```

## 下载源码

```text
git clone https://github.com/mzyuan-metax/torchaudio-mars.git
# 分支：main（上游 main 基线+适配优化）/ 2.4.1（版本分支）
# 上游源：https://github.com/pytorch/audio（tag 2.4.1，BSD-2-Clause）
```

## 编译（离线真卡机）

```text
前置：HPCC SDK（htcc + cu-bridge + ffmpeg/）、cmake≥3.15（4.x 需 USE_OPENMP=0）、
ninja、Python 3.12 venv + Mars 版 torch、离线 sox-14.4.2 源码。
环境变量全量见 mars/QUICK_START.md §1.2（HPCC_PATH/HPCC_CLANG_PATH/
CUCC_CMAKE_ENTRY=2/CUCC_TARGETS=htcore1000/FFMPEG_ROOT/CUDA_HOME=cu-bridge/
USE_OPENMP=0/PATH/LD_LIBRARY_PATH/HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3/MAX_JOBS/
AUDIO_BUILD_HPCC_VERSION/TORCHAUDIO_SOX_SRC_DIR）。
构建：python setup.py bdist_wheel → dist/torchaudio-*.whl（8 .so + torio 包）。
安装：pip install --no-index --find-links <wheels-dir> dist/torchaudio-*.whl
```

## 运行环境（三件运行时依赖）

```text
1. 真实 libsox.so（仓库内为链接 stub；sox 源码构建产物置入 LD_LIBRARY_PATH）
2. SDK ffmpeg 库 + xcb 库（torio ffmpeg 扩展经 libavdevice 依赖 libxcb-shm.so.0）
3. libhtomp.so（$HPCC_PATH/htgpu_llvm/lib；非交互 shell 须显式 LD_LIBRARY_PATH）
一键：source mars/tests/env_mars.sh（自动探测并固化全部路径）
```

## 验证

```text
一键功能测试：bash mars/tests/run_all.sh（TA_BENCH=1 追加 CUCTC 吞吐基准）
存档脚本：CUDA_VISIBLE_DEVICES=1 python test_torchaudio_mars.py（6 项判据）
上游套件子集：bash mars/tests/run_upstream.sh（TA_UPSTREAM_GPU=1 追加 GPU 子集）
判过核心：CUCTC GPU 解码 token 序列 vs 纯 torch 贪心参考完全一致；
wav 往返 max|diff| < 1e-4；sox effects 采样率换算正确；kaldi fbank (T,23)。
GPU 纪律：GPU1 + flock /home/test/.gpu-test.lock；测前 ht-smi 查空闲、测毕复核；
禁 pkill -f；CPU 密集 taskset -c 0-7 nice -n 10。
```

## 运行 Demo

```text
source mars/tests/env_mars.sh
python mars/samples/cuctc_gpu_decode_demo/run_demo.py
# 预期：GPU 解码与贪心参考逐样本一致（[OK] 行）+ nbest 假设得分降序
```

## 维护约定（摘要）

- 源码树保持上游原样；新增文件一律入 mars/；
- 推送前过 audit.sh 红线门禁（禁串/GPU 型号/SDK 版本号/CI 文件）；
- commit 无版本号（Conventional：test:/docs:/fix:）；README 禁 SDK 版本号；
- 双仓提交：GitHub（全量规范 + Projects 回写）+ Gitee 镜像（代码/tag/Release）。
