# TESTING — 测试脚本用法与结果判读

## 一键入口

```bash
# 功能测试闭环（CPU + GPU1，GPU 模块 flock 排队）
bash mars/tests/run_all.sh

# 追加 CUCTC 吞吐基准
TA_BENCH=1 bash mars/tests/run_all.sh

# 上游测试套件子集（需 pytest/expecttest/parameterized）
bash mars/tests/run_upstream.sh                     # CPU 子集
TA_UPSTREAM_GPU=1 bash mars/tests/run_upstream.sh   # + GPU 子集
TA_UPSTREAM_GPU_ONLY=1 bash mars/tests/run_upstream.sh  # 仅 GPU 子集
```

可覆盖环境变量（`mars/tests/env_mars.sh`）：`TA_TEST_GPU`（默认 1）、
`TA_GPU_LOCK`（默认 `/home/test/.gpu-test.lock`）、`TA_GPU_LOCK_WAIT`（默认 7200s）、
`TA_TEST_TIMEOUT`（默认 900s/模块）、`TA_VENV`、`TA_LOG_DIR`、`TA_BENCH`。

## 模块与判过标准

| 模块 | 设备 | 判过标准 |
|---|---|---|
| `test_env_probe.py` | CPU | 版本含 mars 标识；核心扩展加载无异常；**libsox 行为探测 = REAL**（gain -6dB 幅值比 0.4–0.6 且有限——stub 判据）；torio ffmpeg 扩展可初始化 |
| `test_cuctc.py` | **GPU** | 9 类用例：GPU 解码 token 序列 vs 纯 torch 贪心参考**完全一致**（回归基线/最小词表/结构化多 batch/全 blank 空输出/变长 encoder_out_lens/重复 token 合并/nbest 降序且首假设==贪心/长序列 T=2048/blank_skip_threshold 鲁棒） |
| `test_io.py` | CPU | wav 往返（默认 ffmpeg 后端 s16 量化界 <1e-4 + 显式 sox 后端 <1e-4）；int16 编码量化界；切片与整文件加载逐位一致；多声道/channels_first=False/info；torio flac 写读回 <1e-3、aac/ogg 写、mp3 编码面探测（缺编码器=如实记录）；StreamReader wav/flac 帧数 ±10% |
| `test_sox_effects.py` | CPU | speed 0.8/2.0 采样率换算（12800/32000）；gain -3 幅值比 =10^(-3/20)±0.02；reverse 与 torch.flip 逐样本 <1e-6；多效应链；多声道；apply_effects_file（读文件→效应→Tensor，sr=12800）；effect_names 面；非法效应名必须抛异常。**无真实 libsox 全组条件跳过** |
| `test_ops_cpu.py` | CPU | kaldi fbank (T,23)/mfcc/spectrogram (T,257)/mel 互逆精确/vtln 单调；functional 49 项深度（resample 往返/gain dB 语义/mu-law 量化界/amp↔DB 互逆/spectrogram↔inverse corr>0.999/speed/pitch_shift/detect_pitch 220Hz/vad trimming 语义（正弦全裁+真实语音裁短）/rnnt_loss 值+梯度/forced_align 结构/merge_tokens spans/edit_distance/add_noise SNR<0.5dB/deltas/cmn/preemp↔deemp/biquad 族 10 项/riaa 44.1k/效果族 6 项/convolve 脉冲响应/mask/phase_vocoder/griffinlim corr>0.7/psd）；transforms 11 项（Resample==F.resample 等）。LAPACK 族（frechet/rtf/mvdr）平台约束条件跳过 |
| `test_api_surface.py` | CPU | 公开 API 面清点分级：DEEP（深度验证）/SURFACE（可导入+可调用+签名内省）/ENV_LIMITED（网络/依赖受限，不计分母）；输出 `[API]` 行供报告解析 |
| `bench_cuctc.py` | **GPU** | 数据收集型（恒 rc=0）：5 组 shape 的解码延迟中位/吞吐（warmup 2 + 计时 10，钉卡） |

## 结果判读

- 每模块末行 `RESULT <script> pass=N fail=N skip=N`；run_all 聚合入
  `mars/tests/last_run/SUMMARY.txt`，任一 FAIL → 总体 rc=1。
- **SKIP = 环境受限条件跳过**（四态清单中「不计入分母」项）：如 CPU 模式下
  探针的 GPU 可见性、无真实 libsox 时的 sox 组、LAPACK 平台约束族、
  测试资产缺失时的 vad 语音用例。SKIP 不算失败，但须在覆盖率清单中如实登记。
- 日志：`mars/tests/last_run/test_*.log`（逐模块）+ `SUMMARY.txt`（聚合）+
  `htsmi_before/after_gpu.txt`（GPU 段前后快照）。`last_run/` 不入库（.gitignore）。
- 上游套件：`run_upstream.sh` 日志在 `TA_LOG_DIR`（默认同 last_run，
  `upstream_*.log`）；环境受限 skip（kaldi oracle/soundfile/CUDA 类）如实
  计入 skipped，判定以 `mars/reports/` 与 AGENTS.md §6 为准。

## 测试资产依赖

- vad 语音用例：上游资产 `test/torchaudio_unittest/assets/vad-go-mono-32000.wav`
  （自动探测本检出或 `/home/test/fa-build/torchaudio` 构建树；缺失则跳过该用例）。
- 其余用例零外部资产（合成信号/结构化发射）。

## Demo

`mars/samples/cuctc_gpu_decode_demo/`：CUCTC GPU 解码演示（结构化发射→GPU
解码→与贪心参考对拍→nbest 假设打印）。运行见 `mars/samples/README.md`。
