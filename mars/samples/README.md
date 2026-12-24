# mars/samples/ — Demo 案例总述

一案例一文件夹：可运行入口 + 输入数据 + 运行结果 + 案例 README。

| 案例 | 说明 | 运行方式 |
|---|---|---|
| `cuctc_gpu_decode_demo/` | CUCTC GPU 解码演示：结构化 CTC 发射 → `cuda_ctc_decoder`（Mars GPU bitonic 解码路径）→ 与纯 torch 贪心参考对拍 → nbest 假设输出 | `source mars/tests/env_mars.sh && python mars/samples/cuctc_gpu_decode_demo/run_demo.py` |

运行前提：真机 Mars GPU 环境（`mars/tests/env_mars.sh` 固化环境）；
GPU 由 `CUDA_VISIBLE_DEVICES` 决定（默认 GPU1，遵守 flock 排队纪律）。

各案例文件夹内 `result_*.txt` 为一次真机运行的真实输出存档。
