# ENV — 离线真机环境快照

> 环境事实记录（不含内网 IP/凭据）。约束与踩坑见根目录 `AGENTS.md`；
> 编译复现步骤见 `QUICK_START.md`。

## 硬件与系统

| 项 | 值 |
|---|---|
| GPU | 2× Mars GPU（测试用 GPU1；GPU0 为外部服务，勿动） |
| CPU | 128 核 x86_64 |
| 内核驱动 | Kernel Mode Driver 3.100.2（ht-smi 3.100.2） |
| 网络 | air-gapped（离线；依赖全部本地 wheelhouse） |

## 软件栈

| 项 | 值 |
|---|---|
| HTHPCC SDK | `/opt/hpcc`（Version.txt: 3.10.2.6） |
| 编译器 | `htcc`（`/opt/hpcc/bin`）+ cu-bridge（`/opt/hpcc/tools/cu-bridge`，含 cmake_hpcc/make_hpcc/ninja_hpcc 包装器） |
| cu-bridge 目标 | `CUCC_TARGETS=htcore1000`、`CUCC_CMAKE_ENTRY=2` |
| SDK ffmpeg | `/opt/hpcc/ffmpeg/`（libavcodec.so.58 / libavformat.so.58 / libavutil.so.56 / libavdevice.so.58 / libavfilter.so.7 / libswscale.so.5 / libswresample.so.3；**无 mp3 编码器**（无 libmp3lame）；有 flac/aac/vorbis/pcm 编码器；muxer：wav/flac/mp3(容器)/matroska/ogg/adts） |
| Python | 3.12.11（`/home/test/fa-venv`，venv；conda base `/opt/conda`） |
| PyTorch | 2.13.1+torch2.13.1-hpcc3.10.2.6（**CPU 侧无 LAPACK**：`torch.linalg` CPU 算子不可用——平台 torch 构建约束） |
| torchaudio | 2.4.1+mars3.10.2.6torch2.13（本仓构建产物，8 .so + torio 包） |
| cmake/ninja | 构建机经 pip wheelhouse 提供（cmake 3.31.10 / ninja 1.13.2；系统 cmake 4.x 时需 `USE_OPENMP=0`） |

## 关键路径口径

| 用途 | 路径 |
|---|---|
| venv（含 torchaudio/torch） | `/home/test/fa-venv` |
| 构建树（产出 wheel 的源码树） | `/home/test/fa-build/torchaudio`（与仓库 HEAD 关键文件 md5 一致） |
| 测试检出（mars/tests 运行处） | `/home/test/torchaudio-mars-test` |
| sox 源码与构建产物 | `/home/test/fa-offline/sox-14.4.2`（`src/.libs/libsox.so.3.0.0` 真实库；`src/sox` CLI v14.4.2——上游 sox_effect 测试 oracle） |
| torchaudio 包内 libsox | `.../site-packages/torchaudio/lib/libsox.so`（已置真实库，md5 与 sox 构建产物一致） |
| xcb 库（SDK ffmpeg 链依赖） | `/home/test/fa-offline/xcb-libs`（libxcb-shm/shape/xfixes） |
| 构建/测试依赖 wheelhouse | `/home/test/mars-build/pip_deps`（cmake/ninja/pytest/expecttest/parameterized 等） |
| 发布 wheel | `/home/test/vllm-build/eco-wheels/torchaudio-2.4.1+mars3.10.2.6torch2.13-cp312-cp312-linux_x86_64.whl` |

## 环境变量全集（运行/测试口径）

`mars/tests/env_mars.sh` 固化的完整集合（source 即可用）：

```bash
HPCC_PATH=/opt/hpcc
PATH=$VIRTUAL_ENV/bin:$HPCC_PATH/ffmpeg/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:<sox-src>:$PATH
LD_LIBRARY_PATH=<sox .libs>:<xcb-libs>:$HPCC_PATH/ffmpeg/lib:$HPCC_PATH/ffmpeg/thirdparty/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib
CUDA_VISIBLE_DEVICES=1        # GPU1；CPU 测试置空
```

构建期追加变量（`AUDIO_BUILD_HPCC_VERSION`、`TORCHAUDIO_SOX_SRC_DIR`、
`USE_OPENMP=0`、`CUCC_*`、`FFMPEG_ROOT`、`CUDA_HOME`、`HTCC_TOOLCHAIN_PROGRAM_TIMEOUT`、
`MAX_JOBS`）见 `QUICK_START.md` §1.2 与根目录 `AGENTS.md`。

## 测试依赖（上游套件子集）

`requirements-test.txt`：pytest（9.2.0 已装）、expecttest（0.3.0，wheelhouse）、
parameterized（0.9.0，本地下载入 wheelhouse）、scipy（已装）、scikit-learn
（**未装**——涉 sklearn 的上游测试不可跑，如实记录）、Pillow（已装）。
soundfile 后端：环境无 libsndfile 且无 wheel → 不可用（backend 测试中
soundfile 参数化族如实记环境受限）。

## GPU 调度口径

- 排队锁：`flock -w 7200 /home/test/.gpu-test.lock`（`mars/tests/run_all.sh`
  的 GPU 模块自动使用；锁目录不存在则跳过锁直接跑）；
- 测前 `ht-smi` Process 段确认目标卡空闲；测毕复核释放；
- 禁 `pkill -f`（精确 PID kill）；CPU 密集任务 `taskset -c 0-7 nice -n 10`。
