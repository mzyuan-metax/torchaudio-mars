# CUCTC GPU 解码 Demo

## 运行

```bash
# 真机（Mars GPU 环境）
source mars/tests/env_mars.sh
python mars/samples/cuctc_gpu_decode_demo/run_demo.py
```

## 做什么

1. 构造 3 个样本的结构化 CTC 发射序列（每 token 占 2 帧 + blank 间隔帧，
   含 blank 隔开的重复 token 用例 `[2, 2, 5]`——CTC 语义下保留为两个独立
   token，见下注）；
2. `cuda_ctc_decoder`（`libctc_prefix_decoder`，USE_HPCC bitonic 内核路径，
   nbest=1 / beam=5——nbest=1 为推荐口径，nbest>1 有上游缺陷见
   `mars/docs/KNOWN-ISSUES.md` KI-TA-12）GPU 解码；
3. 与纯 torch CTC 贪心参考（argmax 路径去连续重复、去 blank）逐样本对拍；
4. 打印每样本首假设对拍结果（`[OK]`/`[MISMATCH]`）与 nbest=3 假设及得分。

## 预期输出

```text
torchaudio=2.4.1+mars...
device=Mars GPU
[OK] sample 0: gpu=[1, 2, 3] ref=[1, 2, 3]
    nbest[0] tokens=[1, 2, 3] score=...
[OK] sample 1: gpu=[4, 1, 4, 2] ref=[4, 1, 4, 2]
    nbest[0] tokens=[4, 1, 4, 2] score=...
[OK] sample 2: gpu=[2, 2, 5] ref=[2, 2, 5]  # 两个 2 隔 blank 帧，CTC 语义保留
    nbest[0] tokens=[2, 2, 5] score=...
RESULT: ALL-MATCH
```

> CTC 重复 token 语义：相邻重复帧合并为单 token；被 blank 帧隔开的重复
> token 保留为独立 token（sample 2 即此情形，与参考实现一致）。

退出码：0 = 全部一致；1 = 存在不一致；2 = 无 GPU（SKIP）。

## 结果存档

`result_2026-12-25.txt` — 2026-12-25 真机运行输出（GPU1）。
