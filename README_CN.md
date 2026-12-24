# torchaudio-mars

[English](README.md)

## 1. 概述

**torchaudio** 是 PyTorch 的音频库：音频 I/O、数据集、语音处理函数与变换——
基于 PyTorch 算子构建，autograd 友好、张量风格一致。本仓是 torchaudio 的
**Mars HTHPCC（hpcc）源码移植版**：保持上游算法与接口不变，完成到 hpcc 工具
链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的构建适配，并已在真实 Mars GPU
上完成编译与功能验证。

- 上游源：[pytorch/audio](https://github.com/pytorch/audio)（tag 2.4.1，BSD-2-Clause）
- 本移植：[mzyuan-metax/torchaudio-mars](https://github.com/mzyuan-metax/torchaudio-mars)

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 2.4.1 | `main` | 支持，真卡验证通过 | 移植基线 + Mars 适配；功能测试闭环（`mars/tests/`） |
| 2.4.1 | `2.4.1` | 支持，真卡验证通过 | 版本分支，与 `main` 同树（文档按版本裁剪） |

## 2. 特性

**支持**：
- 上游功能面完整保留：音频 I/O（wav 经 sox 后端与 torio ffmpeg 后端；
  flac/aac/ogg 经 torio）、数据集、变换、functional 算子、kaldi 合规特征、
  CUCTC GPU 解码；
- CUCTC GPU 解码（`libctc_prefix_decoder`，Mars GPU bitonic 内核路径）：
  token 序列与纯 torch CTC 贪心参考完全一致（10/10 检查项，含变长、全
  blank、重复 token、nbest、长序列）；
- 全部原生扩展构建产出（8 个 `.so` + torio 包）；
- wav 往返在参考精度内一致；sox effects 经真实 `sox` CLI oracle 对拍验证
  （上游 330 项中 322 项通过）。

**不支持 / 已知限制**：
- sox effects / sox io 后端需环境提供真实 `libsox.so`（仓内 `libsox.so` 为
  仅链接 stub，运行时调用会段错误）；
- mp3 编码不可用（SDK ffmpeg 无 libmp3lame；环境 sox 构建无 flac/mp3/vorbis
  格式库——flac/aac/ogg 经 torio 可用）；
- `frechet_distance` / `rtf_evd` / `rtf_power` / `mvdr_weights_*` 不可用
  （平台 PyTorch CPU 构建无 LAPACK；GPU `eig` 需 MAGMA）；
- 视频解码扩展（pyav/torchcodec 后端）未构建；
- 关闭 OpenMP 构建（cmake 4.x 兼容；CPU kernel 无 OpenMP 并行，torch 侧
  线程并行不受影响）；
- `datasets` / `pipelines` / `utils.download*` 需网络（离线环境未实测）。

## 3. 功能

核心能力：

- **音频 I/O**：`torchaudio.load/save/info`；sox 后端（wav 及 sox 原生格式）
  与 torio ffmpeg 后端（flac/aac/ogg 写、`StreamReader`/`StreamWriter` 流式
  读写）；切片（`frame_offset`/`num_frames`）、多声道、int16 编码；
- **变换与 functional**：重采样、谱/逆谱、mel/fbank 特征、双二阶滤波族、
  时间/音高处理、VAD、RNNT 损失与强制对齐、相位声码器、Griffin-Lim；
- **kaldi 合规**：`fbank`/`mfcc`/`spectrogram`，kaldi 兼容分帧与 mel 翘曲；
- **CUCTC GPU 解码**：`cuda_ctc_decoder` 在 Mars GPU 上执行 CTC 束搜索。

测试覆盖（真实 Mars GPU；`mars/tests/run_all.sh` 可复现）：

- **算子**：CUCTC GPU 解码 10/10 检查项 + CPU 算子面 51/51 检查项通过；
  5 项 linalg 族不支持（平台 PyTorch 无 CPU LAPACK——平台约束，非移植缺口）；
  算子覆盖率 61/66 = 92.4%。明细：[mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)
- **函数 API**：支持率 118/124 = 95.2%（74 行为级深度 + 44 可达级冒烟；
  6 项不支持且原因具体；65 项环境受限不计分母）。明细：
  [mars/reports/api-coverage.md](mars/reports/api-coverage.md)
- 上游测试套件子集真机实证：3169 项通过；失败项全部归因环境/平台约束
  （soundfile 后端缺失、kaldi 二进制 oracle 缺失、平台 LAPACK/MAGMA、编码面、
  GPU 严格容差断言）——逐模块明细见 [AGENTS.md](AGENTS.md) §6。

## 4. 提示词

```text
检测 Mars HTHPCC 环境（HPCC_PATH / htcc / 空闲 GPU / venv+torch / 真实
libsox.so）→ git clone https://github.com/mzyuan-metax/torchaudio-mars.git
→ 按 mars/QUICK_START.md 编译（USE_OPENMP=0、TORCHAUDIO_SOX_SRC_DIR 离线
sox）→ pip install --no-index --find-links <wheels-dir> dist/torchaudio-*.whl
→ bash mars/tests/run_all.sh（真卡验证）→
python mars/samples/cuctc_gpu_decode_demo/run_demo.py（Demo）
```

完整版与约束：[mars/PROMPT.md](mars/PROMPT.md)

## 5. 编译

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export USE_OPENMP=0
export TORCHAUDIO_SOX_SRC_DIR=/path/to/sox-14.4.2
python setup.py bdist_wheel
```

完整环境、依赖与实机注意事项：[mars/QUICK_START.md](mars/QUICK_START.md)
与 [AGENTS.md](AGENTS.md) §4。

## 6. 验证

```bash
pip install --no-index --find-links <wheels-dir> dist/torchaudio-*.whl
bash mars/tests/run_all.sh
CUDA_VISIBLE_DEVICES=1 python test_torchaudio_mars.py
```

测试条件：真实 Mars GPU；sox 项需环境提供真实 `libsox.so`。逐项判过标准与
实测数据：[AGENTS.md](AGENTS.md) §6；详细验证用法：
[mars/QUICK_START.md](mars/QUICK_START.md) §3。

## 7. 运行（Demo）

```bash
source mars/tests/env_mars.sh
python mars/samples/cuctc_gpu_decode_demo/run_demo.py
```

Demo 案例清单：[mars/samples/README.md](mars/samples/README.md)。详细运行
说明与包名由来：[mars/QUICK_START.md](mars/QUICK_START.md) §4。

## 8. Requirements

- **硬件**：Mars GPU（2 卡 Mars 机器验证；单卡测试）；
- **软件**：HTHPCC SDK ≥ 3.10.2.6（含 `htcc`、`tools/cu-bridge`、`ffmpeg/`）、
  配套内核驱动；cmake ≥ 3.15（4.x 需 `USE_OPENMP=0`）、ninja；Python 3.12
  venv；
- **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| [pytorch-mars](https://github.com/mzyuan-metax/pytorch-mars) | 2.13 | Mars 版 PyTorch（前置） |
| sox | 14.4.2 | 源码构建 → 环境真实 `libsox.so` |
| ffmpeg | SDK 自带 | `$HPCC_PATH/ffmpeg/`（torio 后端） |

- 精确版本锁定：[mars/requirements.txt](mars/requirements.txt)；离线安装
  脚本：[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 9. Release 情况

- tag `v2.4.1` 携带预编译 wheel 附件——见 [Releases](../../releases) 页；
- 许可：[LICENSE](LICENSE)（BSD-2-Clause，保留上游许可证）。若本项目对您的
  研究有帮助，请引用原始工作：

```bibtex
@article{yang2021torchaudio,
  title={TorchAudio: Building Blocks for Audio and Speech Processing},
  author={Yao-Yuan Yang and others},
  journal={arXiv preprint arXiv:2110.15018},
  year={2021}
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
