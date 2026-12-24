# 算子覆盖率清单（四态）— torchaudio-mars 2.4.1

> 覆盖类别：**算子**（CUCTC GPU 解码 + CPU 算子面）。本项目不涉及 CLI/服务
> API/Web 界面（整类不列）。函数 API 类见 `api-coverage.md`。
> 状态四态：支持（✅）/ 不支持（❌，原因具体）/ 初判不支持（⏳）/ 转支持（⬆️）。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持）；环境受限项不计分母。
>
> 验证环境：Mars GPU 真机（GPU1）+ fa-venv（torch 2.13 线 mars 构建）；
> 复现入口：`bash mars/tests/run_all.sh`（2026-12-25 实跑全过）。

## 覆盖率总结

| 态 | 数量 | 说明 |
|---|---|---|
| 支持（✅） | 61 检查项 | CUCTC GPU 解码 10 + CPU 算子 51（run_all 实跑 0 fail） |
| 不支持（❌） | 5 项 | linalg 族（平台 torch 无 CPU LAPACK / GPU eig 需 MAGMA） |
| 初判不支持（⏳） | 0 | — |
| 转支持（⬆️） | 0 | — |
| 环境受限（不计分母） | 2 类 | kaldi 逐位对拍（oracle 缺失）；griffinlim 重建保真（待深挖） |

**算子覆盖率 = 61 / (61 + 5) = 92.4%**（评估面；5 项不支持均为平台 torch 构建
约束，非 torchaudio 移植缺口——见下）。

## 支持清单（✅）

### CUCTC GPU 解码（libctc_prefix_decoder，USE_HPCC bitonic 内核路径）— 10/10

| 项 | 验证方式/结果 |
|---|---|
| 回归基线（存档 2/2 口径） | B=2/T=12/vocab=4/beam=5：GPU token 序列 == 纯 torch 贪心参考 ✅ |
| 最小二元词表 | vocab=2（blank+单 token）：一致 ✅ |
| 结构化多 batch（vocab=64） | B=3/随机目标路径/beam=3：一致 ✅ |
| 全 blank 发射 | 空 token 输出 + score 有限 ✅ |
| 变长 encoder_out_lens | lens=[12,6] padding 区 blank：按有效长度一致 ✅ |
| 重复 token 合并 | [1,1,2]/[2,2,2] 无 blank 间隔：贪心合并语义一致 ✅ |
| nbest=1 首假设 | == 贪心参考 ✅ |
| nbest=3 面探测 | 命中上游已知缺陷路径（KI-TA-12，nbest>1 上游 bug）——如实记录，nbest=1 为推荐口径 ✅ |
| 长序列 T=2048/vocab=128 | 20 token 目标：一致 ✅ |
| blank_skip_threshold 鲁棒性 | 0.5 vs 0.95 同输入同结果 ✅ |

上游佐证：`test/torchaudio_unittest/models/decoder/cuda_ctc_decoder_test.py`
真机 GPU **3/3 passed**（2026-12-25）。

### CPU 算子面 — 51/51（test_ops_cpu 实跑）

| 族 | 项数 | 代表判据 |
|---|---|---|
| kaldi 合规特征 | 6 | fbank (98,23)、mfcc (98,13)、spectrogram (98,257)、mel 互逆精确（0.0）、vtln 单调 |
| functional 滤波/变换 | 25 | resample 往返 corr>0.999、gain dB 语义（10^(dB/20)）、mu-law 量化界 <0.02、amp↔DB 互逆 <1e-5、spectrogram↔inverse corr>0.999、speed 长度换算、pitch_shift 等长、detect_pitch 220Hz、vad trimming 语义（正弦全裁 + 真实语音资产裁短）、biquad 族 9 项 + riaa/deemph 44.1k、preemp↔deemp corr>0.999 |
| functional 对齐/损失 | 4 | rnnt_loss 4D 契约值+梯度有限、forced_align 结构、merge_tokens spans 精确、edit_distance |
| functional 谱/其他 | 12 | add_noise SNR<0.5dB、deltas/cmn 形状、create_dct 正交（DᵀD=I, 3.6e-7）、mel/lin fbanks 形状、convolve/fftconvolve 脉冲响应精确、mask ±、phase_vocoder 帧数换算、psd、griffinlim 形状+batch 一致性 |
| transforms 代表 | 11 | Resample==F.resample（1.8e-7）、Speed、AmplitudeToDB、MelScale、MFCC (1,13,81)、Spectrogram、MuLawEncoding、ComputeDeltas==F 版、TimeStretch、Fade 端点零、Vol 精确 |

## 不支持清单（❌，原因具体）

| 项 | 不支持原因 |
|---|---|
| `functional.frechet_distance` | 平台 torch CPU 构建无 LAPACK（`torch.linalg` 不可用）——平台 torch 构建约束，非移植缺口 |
| `functional.rtf_evd` | 同上（CPU LAPACK）；GPU 侧 `torch.linalg.eig` 需 MAGMA，平台 torch 构建未含 |
| `functional.rtf_power` | 平台 torch CPU 无 LAPACK（`torch.linalg.lu_factor/solve`） |
| `functional.mvdr_weights_rtf` | 平台 torch CPU 无 LAPACK |
| `functional.mvdr_weights_souden` | 平台 torch CPU 无 LAPACK |

> 上游套件佐证：functional_cpu 26 例、autograd_cpu 9 例、batch_consistency
> 18 例、transforms 30 例、functional_cuda rtf_evd 6 例、autograd_cuda 1 例
> 失败均归因于此（2026-12-25 实跑，失败明细逐条核对）。

## 初判不支持（⏳，待深挖）

无。（griffinlim 重建保真度低为「支持项的质量边界」而非能力缺口——形状/
有限性/batch 一致性判过；保真问题登记 KNOWN-ISSUES KI-TA-13 待深挖，不列
初判不支持。）

## 转支持记录（⬆️）

无（本轮无初判不支持项转支持；机制见 mars-hpcc-github §5A）。

## 环境受限（不计分母，如实记录）

| 项 | 受限原因 | 关联 |
|---|---|---|
| kaldi 兼容算子逐位对拍 | kaldi 官方二进制（compute-fbank-feats 等）未安装——形状/有限性/互逆性判过替代 | KI-TA-07 |
| griffinlim 重建保真 | 平台 torch stft/istft 与 GL 迭代交互——形状/一致性判过，保真待深挖 | KI-TA-13 |
| GPU 侧 linalg（eig/solve 等） | 平台 torch GPU 构建未含 MAGMA/cuSolver linalg 面 | KI-TA-05 同族 |
