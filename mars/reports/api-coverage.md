# 函数 API 覆盖率清单（四态）— torchaudio-mars 2.4.1

> 覆盖类别：**函数 API**（torchaudio 公开 API 面，按模块族组织）。算子类见
> `ops-coverage.md`。CLI/服务 API/Web 不涉及（整类不列）。
> 分级口径（与 `mars/tests/test_api_surface.py` 输出一致）：
> - **DEEP**（支持-行为级）：数值/行为断言深度验证（test_cuctc/test_io/
>   test_sox_effects/test_ops_cpu 的 check 名单）；
> - **SURFACE**（支持-可达级）：可导入 + 可调用 + 签名可内省（不执行业务
>   调用——避免副作用/资产依赖）；
> - **GAP**（不支持）：确认能力缺口，原因具体，计入分母；
> - **ENV_LIMITED**（环境受限）：网络/依赖受限未实测，**不计分母**。
>
> 数据源：2026-12-25 `run_all.sh` 实跑 `API_INVENTORY` 行（total=189）。

## 覆盖率总结

| 态 | 数量 | 说明 |
|---|---|---|
| 支持-DEEP（✅） | 74 | 行为级验证 |
| 支持-SURFACE（✅） | 44 | 可达级冒烟（含 2 个属性型 API：version 子模块、git_version 常量） |
| 不支持-GAP（❌） | 6 | linalg 族 5 + apply_codec 1（原因见下） |
| 初判不支持（⏳） | 0 | — |
| 转支持（⬆️） | 0 | — |
| 环境受限（不计分母） | 65 | datasets 44 + pipelines 8 + kaldi_io 10 + utils 2 + ctc_decoder 1 |

**函数 API 支持率 = (74 + 44) / (74 + 44 + 6) = 118 / 124 = 95.2%**（评估面）。
6 项不支持均为平台/编码面约束（非 torchaudio 代码缺口）。

## 模块族明细

| 模块族 | 公开面 | DEEP | SURFACE | GAP | ENV_LIMITED |
|---|---|---|---|---|---|
| `torchaudio.functional` | 61 | 48 | 7 | 6 | 0 |
| `torchaudio.transforms` | 36 类 | 11 | 25 | 0 | 0 |
| `torchaudio.compliance.kaldi` | 10 | 6 | 4 | 0 | 0 |
| `torchaudio.sox_effects` | 5 | 3 | 2 | 0 | 0 |
| `torchaudio.io` + 顶层 load/save/info | 5 | 5 | 0 | 0 | 0 |
| `torchaudio.models.decoder` | 2 | 1（cuda_ctc_decoder） | 0 | 0 | 1（ctc_decoder） |
| 顶层（backends/version 等） | 6 | 0 | 6 | 0 | 0 |
| `torchaudio.datasets` | 44 | 0 | 0 | 0 | 44 |
| `torchaudio.pipelines` | 8 | 0 | 0 | 0 | 8 |
| `torchaudio.utils`（download*） | 2 | 0 | 0 | 0 | 2 |
| `torchaudio.kaldi_io` | 10 | 0 | 0 | 0 | 10 |
| **合计** | **189** | **74** | **44** | **6** | **65** |

### DEEP 74 项（行为级，按族；functional 48 + transforms 11 + kaldi 6 + sox 3 + io 5 + decoder 1）

- **functional 48**：resample、gain、mu_law_encoding/decoding、amplitude_to_DB、
  DB_to_amplitude、spectrogram、inverse_spectrogram、speed、pitch_shift、
  detect_pitch_frequency、vad、rnnt_loss、forced_align、merge_tokens、
  edit_distance、add_noise、compute_deltas、sliding_window_cmn、create_dct、
  melscale_fbanks、linear_fbanks、preemphasis、deemphasis、lowpass/highpass/
  allpass/bandpass/band/bandreject/bass/treble/equalizer_biquad、riaa_biquad、
  dcshift、contrast、overdrive、dither、flanger、phaser、convolve、fftconvolve、
  mask_along_axis(_iid)、phase_vocoder、griffinlim（形状/一致性口径）、psd
- **transforms 11**：Resample、Speed、AmplitudeToDB、MelScale、MFCC、
  Spectrogram、MuLawEncoding、ComputeDeltas、TimeStretch、Fade、Vol
- **kaldi 6**：fbank、mfcc、spectrogram、mel_scale、inverse_mel_scale、
  vtln_warp_freq
- **sox_effects 3**：apply_effects_tensor、apply_effects_file、effect_names
- **io 5**：load、save、info、StreamReader、StreamWriter
- **decoder 1**：cuda_ctc_decoder（CUCTC GPU 解码，10 检查项）

### SURFACE 44 项（可达级：导入+调用+签名内省；属性型 2 项为存在性判过）

- functional 7：lfilter、biquad、filtfilt、spectral_centroid、loudness、
  apply_beamforming、TokenSpan（通用滤波原语/重资产组合类；滤波面已由
  biquad 族 11 项与 preemp/deemp 深度覆盖代表）
- transforms 25：其余变换类（GriffinLim 包装、MelWeighted 族、Vad、
  Loudness、Spectral 族等——实例化签名内省通过）
- kaldi 4：get_mel_banks、mel_scale_scalar、inverse_mel_scale_scalar、
  vtln_warp_mel_freq
- sox_effects 2：init_sox_effects、shutdown_sox_effects
- 顶层 6：list_audio_backends、get_audio_backend、set_audio_backend、AudioMetaData
  （函数/类内省）+ version（子模块属性）+ git_version（常量字符串）

### GAP 6 项（不支持，原因具体）

| 项 | 不支持原因 |
|---|---|
| `functional.frechet_distance` | 平台 torch CPU 无 LAPACK（`torch.linalg` 不可用） |
| `functional.rtf_evd` | 平台 torch CPU 无 LAPACK；GPU eig 需 MAGMA（构建未含） |
| `functional.rtf_power` | 平台 torch CPU 无 LAPACK |
| `functional.mvdr_weights_rtf` | 平台 torch CPU 无 LAPACK |
| `functional.mvdr_weights_souden` | 平台 torch CPU 无 LAPACK |
| `functional.apply_codec` | sox 构建无 flac/mp3 格式库 + SDK ffmpeg 无 mp3 编码器（wav 面经 load/save 路径可用） |

### ENV_LIMITED 65 项（环境受限，不计分母）

| 族 | 数量 | 受限原因 |
|---|---|---|
| datasets | 44 | 需网络下载语料（LIBRISPEECH/VCTK/...，离线环境） |
| pipelines | 8 | get_* 需网络下载模型权重（wav2vec2/RNNT/Tacotron2/...） |
| kaldi_io | 10 | kaldi ark/scp 读取需对应格式资产（本环境未提供） |
| utils.download/download_asset | 2 | 需网络 |
| models.decoder.ctc_decoder | 1 | 依赖 flashlight-text 包（环境未提供，离线无 wheel） |

## 初判不支持（⏳）/ 转支持（⬆️）

无。机制见 mars-hpcc-github §5A 与 `mars/docs/PORT-HISTORY.md` 转支持记录表。
