# UPSTREAM-TRACK — 上游同步追踪

> 记录官方上游 main / tag 的新版本追踪与本次同步/取舍决策。
> 当前基线：上游 tag **2.4.1**（pytorch/audio）。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-16 | tag 2.4.1 | 基线导入（孤儿单提交）；源码级改动仅 extension.py 2 处 | 存档 6 项真卡验证全过 | main / 2.4.1 / v2.4.1 |
| 2026-12-25 | tag 2.4.1（无新版本同步） | 功能测试闭环迭代；未引入上游新 commit | mars/tests 全量 + 上游套件子集真机实跑（见 AGENTS.md §6） | main / 2.4.1 |

## 跟踪口径

- **main 分支**：跟官方 main 基线 + Mars 适配优化增量提交；上游 main 有新
  release/tag 时评估同步（新 tag 分支移植需用户指明目标，不自动猜测——§1A）。
- **2.4.1 版本分支**：承载 2.4.1 适配/优化；与 main 树等价（同 SHA
  `2f24c4a`，tree `f9752c4`——2026-12-25 双检出对齐时记录证据）。
- 上游测试套件（test/torchaudio_unittest）随基线保留原样；可跑面与跳过原因
  见 `mars/tests/run_upstream.sh` 头注与 AGENTS.md §6。
