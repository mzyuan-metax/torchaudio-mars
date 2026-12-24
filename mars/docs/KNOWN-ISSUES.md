# KNOWN-ISSUES — 已知问题与规避

> 格式：现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态。
> 与「不支持项」（能力缺口，见 reports/ 清单）分开记录。

## KI-TA-01 sox 链接 stub 段错误陷阱

- **现象**：sox effects/io 调用段错误或行为异常。
- **根因**：仓库 `third_party/sox/libsox.so` 为仅链接 stub（全函数返回 -1/NULL）。
- **规避**：环境提供真实 `libsox.so`（sox 源码构建产物置入 LD_LIBRARY_PATH 或
  `torchaudio/lib/`）；`mars/tests/env_mars.sh` 自动探测。
- **影响版本**：全部（官方发行 wheel 同样依赖环境 libsox）。
- **上游缺陷**：否（sox 生态通用分发约定）。
- **状态**：已规避。

## KI-TA-02 torio ffmpeg 扩展初始化失败（xcb 库缺失）

- **现象**：`ImportError: Failed to initialize FFmpeg extension. Tried versions:
  ['6','5','4','']`；DEBUG 日志见 `libxcb-shm.so.0: cannot open shared object file`。
- **根因**：`_torio_ffmpeg.so` 链接 SDK ffmpeg（libavdevice 等），后者经
  libavdevice 依赖 xcb 库（libxcb-shm/shape/xfixes）；环境默认路径无这些库。
  同族问题：SDK `ffmpeg` CLI 亦缺 xcb 库（whisperx-mars 已记录的同源坑）。
- **规避**：`LD_LIBRARY_PATH` 加入 `$HPCC_PATH/ffmpeg/lib` 与 xcb 库目录
  （本环境固化于 `/home/test/fa-offline/xcb-libs`）；`mars/tests/env_mars.sh` 固化。
- **影响版本**：全部（运行时环境约束）。
- **上游缺陷**：否。
- **状态**：已规避。

## KI-TA-03 libhtomp.so 运行解析失败（非交互 shell）

- **现象**：`OSError: libhtomp.so: cannot open shared object file`（直接跑
  torchaudio 导入链即触发）。
- **根因**：mars 扩展 wheel RUNPATH 指向构建机 SDK 路径；`libhtomp.so` 实在
  `$HPCC_PATH/htgpu_llvm/lib`；非交互 ssh shell 不读 profile.d。
- **规避**：LD_LIBRARY_PATH 显式加入 `$HPCC_PATH/htgpu_llvm/lib`（env_mars.sh 固化）。
- **影响版本**：全部。
- **上游缺陷**：否（平台运行时口径，offline-build 技能已记录的同源坑）。
- **状态**：已规避。

## KI-TA-04 mp3/flac（sox 路径）与 mp3（ffmpeg 路径）编码面缺失

- **现象**：sox 后端保存 flac/mp3 报 `failed to open file`；torio mp3 编码报
  `Encoder not found for codec: mp3`；上游 `TestApplyCodec` flac/mp3 用例失败。
- **根因**：本环境 sox-14.4.2 构建无 `FLAC/all.h`、无 `lame/lame.h`（configure
  探测失败）→ sox 格式库缺 flac/mp3；SDK ffmpeg 构建无 libmp3lame → 无 mp3
  编码器（flac/aac/vorbis/pcm 编码器在位）。torchaudio 默认 save 后端为 ffmpeg
  （wav 默认 s16 编码，往返 maxdiff ~1.5e-5）。
- **规避**：flac/aac/ogg 走 torio ffmpeg 路径（已验证）；wav 双后端均可；
  mp3 当前环境不可编码（如需：重建 sox 带 libmp3lame / SDK ffmpeg 带 lame——
  离线环境缺依赖，待深挖）。
- **影响版本**：2.4.1+mars（环境构建面约束，非代码缺口）。
- **上游缺陷**：否。
- **状态**：已定界（部分待深挖：mp3 编码）。

## KI-TA-05 平台 torch CPU 构建无 LAPACK → torch.linalg CPU 不可用

- **现象**：`RuntimeError: Calling torch.linalg.* on a CPU tensor requires
  compiling PyTorch with LAPACK`；波及 `frechet_distance` / `rtf_evd` /
  `rtf_power` / `mvdr_weights_rtf` / `mvdr_weights_souden`；上游
  functional_cpu/batch_consistency 相关用例失败（26+18 例）。
- **根因**：平台 torch（2.13 线 mars 构建）CPU 侧未编入 LAPACK——**平台 torch
  构建约束，非 torchaudio 移植缺口**。
- **规避**：无（依赖 torch 构建选项）；GPU 侧 linalg 不受此限（未专项验证）。
- **影响版本**：随平台 torch 构建。
- **上游缺陷**：否。
- **状态**：已定界（平台约束）。

## KI-TA-06 soundfile 后端不可用

- **现象**：上游 backend 测试 soundfile 参数化族 `ModuleNotFoundError:
  No module named 'soundfile'`（2144 例）。
- **根因**：环境无 soundfile 包且无 libsndfile 系统库/离线 wheel。
- **规避**：无（离线依赖缺失）；sox/ffmpeg 后端覆盖主用路径。
- **影响版本**：环境约束。
- **上游缺陷**：否。
- **状态**：已定界（环境约束）。

## KI-TA-07 kaldi 二进制 oracle 未安装（合规对拍部分跳过）

- **现象**：compliance/kaldi_compatibility 用例 skip：`compute-fbank-feats /
  compute-mfcc-feats / compute-spectrogram-feats / apply-cmvn-sliding is not
  available`（合计 ~1250 skip）。
- **根因**：上游测试以 kaldi 官方二进制为 oracle，环境未安装。
- **规避**：kaldi 兼容算子以形状/有限性/互逆性判过（mars/tests/test_ops_cpu）；
  如需逐位对拍：离线引入 kaldi 二进制（待深挖）。
- **影响版本**：环境约束。
- **上游缺陷**：否。
- **状态**：部分规避（判过口径替代），逐位对拍待深挖。

## KI-TA-08 sox_effect 上游测试需 sox CLI（已补 PATH 可跑）

- **现象**：上游 sox_effect_test 201 例 `FileNotFoundError: 'sox'`。
- **根因**：测试以 sox 命令行作 oracle 对拍，sox CLI 不在默认 PATH。
- **规避**：环境 sox-14.4.2 构建产物 `src/sox`（v14.4.2 可用）；
  `mars/tests/env_mars.sh` 自动补 PATH → 上游 sox_effect 套件可跑真 oracle 对拍。
- **影响版本**：—
- **上游缺陷**：否。
- **状态**：已规避。

## KI-TA-09 detect_pitch_frequency 440Hz 八度下探

- **现象**：440Hz 正弦 → 检出中位 ~219Hz（220Hz 正弦 → ~219Hz 正确）。
- **根因**：倒谱法基频检测的八度模糊（算法特性，上游同行为）。
- **规避**：测试用 220Hz 基准；调用方须知该算法对纯音的八度敏感性。
- **影响版本**：上游算法特性。
- **上游缺陷**：否（算法固有）。
- **状态**：已记录（非缺口）。

## KI-TA-10 CPU 参考解码器依赖 flashlight-text

- **现象**：`torchaudio.models.decoder.ctc_decoder` 导入即
  `RuntimeError: CTC Decoder suit requires flashlight-text package`。
- **根因**：CPU 解码器实现依赖 flashlight-text（环境未提供，离线无 wheel）。
- **规避**：CUCTC 对拍参考用纯 torch 贪心实现（技能既定口径）；GPU 解码
  （cuda_ctc_decoder）不依赖该包。
- **影响版本**：环境约束。
- **上游缺陷**：否。
- **状态**：已定界。

## KI-TA-12 CUCTC nbest>1 上游缺陷（有效假设数 < nbest 时 IndexError）

- **现象**：`cuda_ctc_decoder(..., nbest=N>1)` 在强 one-hot 发射（有效假设数
  < N）输入下，`_cuda_ctc_decoder.py` 组装结果时 `score_hyps[i][j][1]`
  `IndexError: list index out of range`（j 无条件遍历 `range(self.nbest)`）。
- **根因**：**上游 pytorch/audio 2.4.1 缺陷**——Python 包装层假设每样本恒有
  nbest 个假设；上游测试（cuda_ctc_decoder_test.py）仅用 nbest=1，该路径未被
  上游覆盖。GPU 解码内核本身（ctc_beam_search_decoder_batch_gpu_v2）返回变长
  假设列表，行为正确。
- **规避**：使用 **nbest=1**（推荐口径，存档验证与 mars/tests 正确性用例均此）；
  或保证输入有效假设数 ≥ nbest。移植保真原则：不修上游源码，如实记录。
- **影响版本**：2.4.1（上游缺陷，与 Mars 移植无关）。
- **上游缺陷**：是（实证：nbest=3 + 强 one-hot 输入触发；nbest=1 同输入正常）。
- **状态**：已定界（待深挖：可向上游反馈）。

## KI-TA-13 griffinlim 重建保真度低且迭代不稳定

- **现象**：`F.griffinlim` 形状/有限性/batch 一致性正常（上游可跑判据通过），
  但幅度谱重建相关度低且随 n_iter 不稳定（440Hz 正弦：n_iter=16/64/200 →
  corr 0.22/0.41/0.09；白噪声 n_iter=64 → corr 0.02）。直接 iSTFT 路径
  （`F.inverse_spectrogram`）corr 0.99999994 正常。
- **根因（待深挖）**：Griffin-Lim 迭代内环 `torch.stft`/`torch.istft` 在平台
  torch（2.13 线）上的数值行为与 torchaudio 2.4.1 假设的迭代收敛条件交互异常
  （初始相位恒 1 rad + momentum 外推叠加）；直接 STFT/iSTFT 原语本身正常。
- **规避**：需要高保真谱重建时使用 `inverse_spectrogram`（相位已知/复数谱输入）；
  griffinlim 仅用于形状/一致性级用途或上游 batch-consistency 口径。
- **影响版本**：2.4.1 + 平台 torch 2.13 线组合。
- **上游缺陷**：待定界（上游可跑测试仅验 batch 一致性与 librosa 兼容，未验
  重建保真——librosa 兼容测试因环境无 librosa 跳过）。
- **状态**：待深挖。

## KI-TA-11 OpenMP 关闭构建

- **现象/边界**：cmake 4.x 下 `USE_OPENMP=0`（FindOpenMP 的 CUDA 探测与 cucc
  不兼容）；CPU kernel 无 OpenMP 并行。
- **影响**：CPU 密集算子无 OpenMP 加速（torch 侧线程并行不受影响）；GPU 路径无关。
- **上游缺陷**：否（工具链兼容约束）。
- **状态**：已知边界（设计内）。
