# PORT-HISTORY — 版本移植记录

> 表格化逐版本记录；「转支持记录」表承载 §5A 初判不支持→转支持机制。

## 版本移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-16 | pytorch/audio 2.4.1 | 3.10.2.6（torch 2.13 线） | `tools/setup_helpers/extension.py` 2 处（CUDA_TOOLKIT_INCLUDE / FETCHCONTENT_SOURCE_DIR_SOX_SRC）；USE_OPENMP=0；TORCHAUDIO_SOX_SRC_DIR 离线 sox | 无专项（功能移植期） | 存档 6 项全过（CUCTC GPU 解码 vs 贪心参考 2/2 一致；wav 往返 3.0e-8；sox effects/kaldi fbank/resample PASS） | main / 2.4.1 / tag v2.4.1 |
| 2026-12-25 | 同上（功能测试闭环迭代） | 3.10.2.6 | 无源码改动；新增 `mars/tests/` 功能测试闭环（6 模块 + 双 runner）、运行环境固化（env_mars.sh：真实 libsox/xcb/sox CLI 探测）、上游套件子集 runner | CUCTC 吞吐基准首批绝对值（mars/PERF.md） | run_all 全量复跑通过；上游套件 CPU/GPU 子集真机实跑（结果见 reports/ 与 AGENTS.md §6） | main / 2.4.1 |

## 转支持记录

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （暂无） | | | | | | |

> 说明：本轮功能测试未发现「初判不支持→转支持」项；mp3 编码面（KI-TA-04）
> 与 kaldi 逐位对拍（KI-TA-07）为「待深挖」而非初判不支持——若后续补齐依赖
> 转支持，按 §5A 机制回填本表。

## 审计整改记录（2026-12-25）

| 日期 | 场景 | 命中 | 定性 | 整改 |
|---|---|---|---|---|
| 2026-12-25 | audit.sh 全树（推送前） | X 系型号 2 处：旧 AGENTS.md 验证表字样 + mars/tests/harness.py 注释字面量 | 真命中（非误报） | AGENTS.md 改泛称 "Mars GPU"；harness 注释去字面量化（正则构造本身不含字面量）；复扫通过 |

## 反哺去向（§0.10 追溯）

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-25 | ① 项目技能 | `mars-hpcc-torchaudio` | 功能测试闭环口径（mars/tests 六模块 + 双 runner）；运行环境三件固化（真实 libsox/xcb 库/sox CLI 探测）；CUCTC 对拍扩展至 9 用例；上游套件可跑面定界（kaldi oracle/soundfile/LAPACK 环境约束分类）；技能稿 `skill-update-SKILL.md`（torchaudio-mars-work 检出）待 lead 双写 |
| 2026-12-25 | ② 平台技能 | `mars-hpcc-offline-build` | libsox 真实库口径（stub 陷阱运行时判据：gain 效应幅值比行为探测）；torio ffmpeg 扩展 xcb 库依赖（libavdevice→libxcb-shm）与 LD_LIBRARY_PATH 固化法；CUCTC GPU 解码对拍方法（结构化 one-hot 发射 + 纯 torch 贪心参考 + 9 类边界用例）——候选晋升平台级（≥2 项目复现口径） |
| 2026-12-25 | ③ 项目规范 | `mars-hpcc-github` | 无新增规范建议（本轮按既有 §5A/§6A 执行；runner flock 语法教训 `flock file cmd`（勿加 `--`）可并入 §9 工具链坑候选） |
