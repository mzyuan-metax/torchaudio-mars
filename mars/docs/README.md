# mars/docs/ 文档索引

| 文档 | 内容 |
|---|---|
| `PORT-DIFF.md` | 相对上游 2.4.1 的差异清单（2 处源码改动 + 构建适配点 + sox stub/CUCTC/运行时适配结论） |
| `PORT-HISTORY.md` | 版本移植记录表 + 转支持记录表 + 反哺去向追溯 |
| `KNOWN-ISSUES.md` | 已知问题与规避（KI-TA-01…11：现象→根因→规避→状态） |
| `UPSTREAM-TRACK.md` | 上游 main/tag 同步追踪与取舍决策 |
| `TESTING.md` | 测试脚本用法、判过标准、结果判读、资产依赖 |

覆盖率四态清单（支持/不支持/初判不支持/转支持）见 `mars/reports/`：
- `ops-coverage.md` — 算子类（CUCTC GPU 解码 + CPU 算子面）
- `api-coverage.md` — 函数 API 类（模块族组织）
