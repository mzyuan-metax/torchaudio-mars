"""CUCTC GPU 解码 demo（torchaudio-mars samples 案例）。

演示：构造结构化 CTC 发射序列 → `cuda_ctc_decoder`（libctc_prefix_decoder，
Mars GPU bitonic 解码路径）解码 → 与纯 torch 贪心参考对拍 → 打印 nbest 假设。

运行（真机，GPU 由环境/CUDA_VISIBLE_DEVICES 决定）：
    source mars/tests/env_mars.sh
    python mars/samples/cuctc_gpu_decode_demo/run_demo.py

预期输出：每个样本的 GPU 解码 token 序列与贪心参考一致（[OK] 行），
以及 nbest=3 的假设与得分（降序）。
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "tests"))
from harness import sanitize  # noqa: E402

VOCAB = ["-", "a", "b", "c", "d", "e"]
TARGETS = [[1, 2, 3], [4, 1, 4, 2], [2, 2, 5]]  # 含重复 token 合并语义


def build(targets, t_per_token=2):
    max_len = max(len(t) for t in targets)
    T = 3 * max_len
    logits = torch.full((len(targets), T, len(VOCAB)), -20.0)
    logits[:, :, 0] = 0.0
    for b, target in enumerate(targets):
        pos = 1
        for tok in target:
            for k in range(t_per_token):
                logits[b, pos + k, 0] = -20.0
                logits[b, pos + k, tok] = 0.0
            pos += t_per_token + 1
    return torch.log_softmax(logits, -1)


def greedy(emissions, blank=0):
    path = emissions.argmax(-1)
    outs = []
    for row in path:
        seq, prev = [], -1
        for t in row.tolist():
            if t != prev and t != blank:
                seq.append(t)
            prev = t
        outs.append(seq)
    return outs


def main():
    import torchaudio
    from torchaudio.models.decoder import cuda_ctc_decoder

    print(f"torchaudio={torchaudio.__version__}")
    print(f"device={sanitize(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else 'CPU(no GPU)'}")
    if not torch.cuda.is_available():
        print("SKIP: 需要可用 GPU（CUCTC 为 GPU 解码路径）")
        sys.exit(2)

    emissions = build(TARGETS).to("cuda")
    lens = torch.full((len(TARGETS),), emissions.shape[1], dtype=torch.int32, device="cuda")

    # nbest=1 为推荐口径（nbest>1 存在上游缺陷，见 mars/docs/KNOWN-ISSUES.md KI-TA-12）
    decoder = cuda_ctc_decoder(tokens=VOCAB, nbest=1, beam_size=5)
    results = decoder(emissions, lens)
    ref = greedy(emissions.cpu())

    all_ok = True
    for b, hyps in enumerate(results):
        got = list(hyps[0].tokens)
        ok = got == ref[b]
        all_ok &= ok
        print(f"[{'OK' if ok else 'MISMATCH'}] sample {b}: gpu={got} ref={ref[b]}")
        for i, h in enumerate(hyps):
            print(f"    nbest[{i}] tokens={list(h.tokens)} score={h.score:.4f}")
    print("RESULT:", "ALL-MATCH" if all_ok else "MISMATCH-FOUND")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
