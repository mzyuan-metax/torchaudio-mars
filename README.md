# torchaudio-mars

## 概述

**torchaudio** 是 PyTorch 的音频库：提供音频 I/O、数据集、语音处理函数与变换。本仓是 torchaudio 的 **Mars HTHPCC（hpcc）源码移植版**：保持 torchaudio 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[pytorch/audio](https://github.com/pytorch/audio)（BSD-2-Clause）。
> **Mars 版本**：`torchaudio2.4.1-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 上游功能面完整保留：音频 I/O、数据集、语音处理函数与变换（含 kaldi fbank、resample 等）；
- CUCTC GPU 解码（`libctc_prefix_decoder`），token 序列与纯 torch CTC 贪心参考完全一致；
- 全部原生扩展构建产出（含 sox 后端、torio ffmpeg 后端）；
- wav 往返（save→load）与参考实现精度内一致。

**不支持 / 已知限制**：
- sox effects / sox io 后端依赖环境提供真实 `libsox.so`（仓库内为仅链接 stub，运行时调用会段错误）；
- 视频解码扩展（pyav/torchcodec 后端）未构建（构建机无对应依赖）；
- cmake 4.x 下关闭 OpenMP 构建（CPU kernel 无 OpenMP 并行；torch 侧并行不受影响）。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.4.1 | 当前基线 |
| `2.4.1` | 2.4.1 | 同版本线历史分支 |

## 编译

前置条件：HPCC SDK（`htcc` + cu-bridge + ffmpeg）+ cmake/ninja + Mars 版 PyTorch venv。

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
python setup.py bdist_wheel
```

完整构建环境、依赖与实机注意事项（含 cu-bridge 入口、sox 离线源码、OpenMP 开关等环境变量全量配置）见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
CUDA_VISIBLE_DEVICES=0 python test_torchaudio_mars.py
```

测试条件：Mars GPU 真卡；sox 项需环境提供真实 `libsox.so`。扩展加载、CUCTC GPU 解码、wav 往返、sox effects、kaldi fbank、resample 全部通过（逐项判过标准与实测数据见 [AGENTS.md](AGENTS.md)）。

## 运行

- 使用形态：安装 wheel 后以 `import torchaudio` 使用（音频 I/O、transforms、functional、CUCTC 解码等）。
- 验证脚本与判过标准见 [AGENTS.md](AGENTS.md)「真卡功能验证」节。
- 算子性能：未开展专项基准（如实标注）。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-2-Clause，保留上游许可证）。若本项目对您的研究有帮助，请引用原始工作：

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
