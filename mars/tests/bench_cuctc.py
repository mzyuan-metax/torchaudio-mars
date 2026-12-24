"""CUCTC GPU 解码吞吐基准（PERF 台账数据源）。

口径说明（mars/PERF.md 同步）：CUCTC 为本仓自带 GPU 解码内核
（libctc_prefix_decoder，USE_HPCC bitonic 路径），SDK 自带算子库（hcBLAS/hcDNN
等）无同口径对照项 → 按 §6A.15「无基线记绝对值 + 测试条件」处理，不做跨口径
对比、不造假。测量条件：钉卡（CUDA_VISIBLE_DEVICES 由 run_all.sh/调用方指定）、
warmup 2 次 + 计时 10 次取中位、每次 torch.cuda.synchronize。

发射序列为强 one-hot 结构（与正确性测试同构），解码为纯解码开销（不含编码）。
输出 TSV（stdout；设 TA_BENCH_OUT 环境变量则同时写文件——入仓前经 harness
.sanitize 泛化设备名）。
"""
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import sanitize, summary  # noqa: E402

SHAPES = [  # (B, T, vocab_size)
    (1, 256, 128),
    (4, 1024, 128),
    (8, 1024, 512),
    (1, 4096, 512),
    (8, 4096, 512),
]
WARMUP, ITERS = 2, 10


def build_emissions(B, T, V, seed=0):
    """结构化 one-hot 发射（每 token 2 帧 + blank 间隔），保证解码路径有效。"""
    gen = torch.Generator().manual_seed(seed)
    max_target = max(1, (T - 1) // 3)
    # token ∈ [1, V-1]（blank=0 保留； randint(1, V) 上界 exclusive）
    targets = [[int(x) for x in torch.randint(1, V, (max_target,), generator=gen)]
               for _ in range(B)]
    logits = torch.full((B, T, V), -20.0)
    logits[:, :, 0] = 0.0
    for b, target in enumerate(targets):
        pos = 1
        for tok in target:
            if pos + 1 >= T:
                break
            logits[b, pos, 0] = -20.0
            logits[b, pos, tok] = 0.0
            logits[b, pos + 1, 0] = -20.0
            logits[b, pos + 1, tok] = 0.0
            pos += 3
    logits = logits + 0.01 * torch.randn(logits.shape, generator=gen)
    return torch.log_softmax(logits, -1)


def main():
    from torchaudio.models.decoder import cuda_ctc_decoder

    if not torch.cuda.is_available():
        print("BENCH SKIP: CUDA 不可用", flush=True)
        sys.exit(0)

    dev = "cuda"
    device_name = sanitize(torch.cuda.get_device_name(0))
    print(f"# device={device_name} torch={torch.__version__}", flush=True)
    print("# B\tT\tvocab\tbeam\tnbest\tmedian_ms\tframes_per_s\tbatch_per_s", flush=True)

    rows = []
    for B, T, V in SHAPES:
        emissions = build_emissions(B, T, V).to(dev)
        lens = torch.full((B,), T, dtype=torch.int32, device=dev)
        decoder = cuda_ctc_decoder(tokens=[str(i) for i in range(V)], nbest=1, beam_size=5)
        for _ in range(WARMUP):
            decoder(emissions, lens)
        torch.cuda.synchronize()
        lat = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            decoder(emissions, lens)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1e3)
        med = statistics.median(lat)
        fps = B * T / (med / 1e3)
        bps = B / (med / 1e3)
        print(f"{B}\t{T}\t{V}\t5\t1\t{med:.3f}\t{fps:.0f}\t{bps:.1f}", flush=True)
        rows.append((B, T, V, med, fps, bps))

    out = os.environ.get("TA_BENCH_OUT")
    if out:
        with open(out, "w") as f:
            f.write(f"# device={device_name}\n")
            f.write("# B\tT\tvocab\tbeam\tnbest\tmedian_ms\tframes_per_s\tbatch_per_s\n")
            for B, T, V, med, fps, bps in rows:
                f.write(f"{B}\t{T}\t{V}\t5\t1\t{med:.3f}\t{fps:.0f}\t{bps:.1f}\n")
        print(f"# written: {out}", flush=True)

    # bench 不产出 PASS/FAIL 主体，恒 0（数据收集型）
    print("RESULT bench_cuctc.py pass=1 fail=0 skip=0", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
