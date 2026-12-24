# mars/ 目录说明

本目录集中存放 torchaudio-mars 移植项目的全部新增文件（上游源码树保持原样，
仅增加本目录与根目录 README/AGENTS 改写）。

## 子目录与文件职责

| 路径 | 职责 |
|---|---|
| `README.md` | 本文件：目录总说明 |
| `QUICK_START.md` | 详细编译/验证/运行步骤（根目录 README 只留代码块） |
| `ENV.md` | 离线真机环境快照（SDK/驱动/工具链/环境变量/wheelhouse 口径） |
| `PERF.md` | 性能基准与优化台账（对照口径、实测绝对值、测量条件） |
| `PROMPT.md` | 完整提示词（根目录 README「提示词」节的完整版） |
| `README.orig.md` | 上游 README 原件备份（不得覆盖丢失） |
| `requirements.txt` | 运行依赖（精确版本，单一事实源；上游自带清单保留原位） |
| `docs/` | 项目文档：逐项清单、PORT-HISTORY、KNOWN-ISSUES、PORT-DIFF、UPSTREAM-TRACK、TESTING（用法）、docs/README 索引 |
| `reports/` | 测试覆盖率摘要与四态清单（ops/api） |
| `benchmarks/` | 性能基准脚本产出的原始结果数据（含测量条件） |
| `samples/` | Demo 案例（一案例一文件夹：入口/数据/结果/README） |
| `tests/` | 可复现测试代码（`run_all.sh` 一键运行；`run_upstream.sh` 上游套件子集） |
| `scripts/` | 依赖安装等脚本（`install_deps.sh` 离线感知） |

## 维护技能（本地技能名，不随仓推送）

- `mars-hpcc-github`：目录结构/README 十节/测试报告四态/发布规范（总规范）
- `mars-hpcc-offline-build`：离线真卡机编译运行方法论
- `mars-hpcc-torchaudio`：本项目专属约定（sox stub 陷阱、CUCTC 对拍口径等）
- `mars-hpcc-audit`：推送前红线审计门禁

## 与根目录 README / AGENTS.md 的分工

- 根目录 `README.md`（英文）/ `README_CN.md`（中文）：面向用户的十节门面，
  编译/验证/运行只留可复制代码块；
- 根目录 `AGENTS.md`：约束、条件、过程描述、验证状态与测试覆盖明细、审计记录；
- 本目录：可复现资产（测试代码/基准数据/逐项清单/案例）与环境事实。
