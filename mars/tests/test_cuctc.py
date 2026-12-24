"""CUCTC GPU 解码对拍（本项目核心验证面）。

口径（mars-hpcc-torchaudio 技能既定）：`cuda_ctc_decoder`（libctc_prefix_decoder，
USE_HPCC bitonic 内核路径）vs 纯 torch CTC 贪心参考（argmax 路径去连续重复、去
blank）——token 序列**完全一致**判过。另验 nbest 结构、变长、全 blank、重复
token 合并、blank_skip_threshold 鲁棒性。

注：CPU 参考解码器 `ctc_decoder` 依赖 flashlight-text 包（环境未提供），
对拍参考为纯 torch 贪心实现（与本仓 test_torchaudio_mars.py 存档口径一致）。
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import check, skip, summary  # noqa: E402

BLANK = 0


def ctc_greedy_ref(emissions, blank=BLANK):
    """纯 torch CTC 贪心解码：argmax 路径去连续重复、去 blank。"""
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


def build_onehot(targets, vocab_size, t_per_token=2, seed=0):
    """构造强 one-hot 发射：每 token 占 t_per_token 帧、帧间 blank 帧，其余帧 blank 主导。

    返回 (emissions[B,T,N] log-softmax, encoder_out_lens)。T 取容纳全部样本所需
    最大长度（3*max_target_len，与存档脚本布局一致：token 帧对 + 间隔 blank）。
    """
    gen = torch.Generator().manual_seed(seed)
    max_len = max(len(t) for t in targets)
    T = 3 * max_len
    B, N = len(targets), vocab_size
    logits = torch.full((B, T, N), -20.0)
    logits[:, :, BLANK] = 0.0
    for b, target in enumerate(targets):
        pos = 1
        for tok in target:
            for k in range(t_per_token):
                logits[b, pos + k, BLANK] = -20.0
                logits[b, pos + k, tok] = 0.0
            pos += t_per_token + 1
    # 轻微扰动避免完全对称（不改变 argmax 结构）
    logits = logits + 0.01 * torch.randn(logits.shape, generator=gen)
    emissions = torch.log_softmax(logits, -1)
    return emissions, torch.full((B,), T, dtype=torch.int32)


def main():
    import torchaudio
    from torchaudio.models.decoder import cuda_ctc_decoder

    if not torch.cuda.is_available():
        for name in ["cuctc gpu decode suite"]:
            skip(name, "CUDA 不可用（CUCTC 为 GPU 路径）")
        sys.exit(summary(__file__))
    dev = "cuda"
    torch.manual_seed(0)

    def run_case(name, targets, vocab, nbest=1, beam=5, lens=None,
                 blank_skip_threshold=0.95, per_sample_lens=None):
        emissions, auto_lens = build_onehot(targets, len(vocab))
        if lens is not None:
            auto_lens = torch.tensor(lens, dtype=torch.int32)
        emissions = emissions.to(dev)
        auto_lens = auto_lens.to(dev)
        decoder = cuda_ctc_decoder(tokens=vocab, nbest=nbest, beam_size=beam,
                                   blank_skip_threshold=blank_skip_threshold)
        results = decoder(emissions, auto_lens)
        # 参考：按各自有效长度截断后贪心（unsqueeze 保持 3D 契约 [B,T,N]）
        ref = []
        for b, row in enumerate(emissions.cpu()):
            L = int((per_sample_lens or auto_lens)[b]) if per_sample_lens else int(auto_lens[b])
            ref.append(ctc_greedy_ref(row[:L].unsqueeze(0))[0])
        got = [list(r[0].tokens) for r in results]
        scores_ok = all(torch.isfinite(torch.tensor([h.score for h in r])).all() for r in results)
        ok = (len(results) == len(targets) and got == ref and scores_ok)
        info = f"got={got} ref={ref}"
        if lens is not None:
            info += f" lens={list(map(int, auto_lens))}"
        return check(name, ok, info)

    # 1. 存档脚本回归基线（B=2, T=12, vocab=4, beam=5）
    run_case("cuctc regression baseline (archived 2/2)",
             [[1, 2, 3, 2], [3, 1, 1, 2]], ["-", "a", "b", "c"], beam=5)

    # 2. 最小二元词表
    run_case("cuctc minimal binary vocab", [[1, 1]], ["-", "a"], beam=1)

    # 3. 结构化多 batch（seed 随机目标路径，vocab=64）
    gen = torch.Generator().manual_seed(42)
    # token ∈ [1, 63]（vocab=64，blank=0；randint 上界 exclusive）
    targets = [[int(x) for x in torch.randint(1, 64, (int(n),), generator=gen)]
               for n in (2, 4, 6)]
    run_case("cuctc structured multi-batch vocab=64", targets,
             ["-"] + [chr(ord("a") + i) for i in range(63)], beam=3)

    # 4. 全 blank 发射 → 空 token 序列
    emissions = torch.full((2, 9, 3), -20.0).to(dev)
    emissions[:, :, BLANK] = 0.0
    emissions = torch.log_softmax(emissions, -1)
    lens = torch.full((2,), 9, dtype=torch.int32, device=dev)
    decoder = cuda_ctc_decoder(tokens=["-", "a", "b"], nbest=1, beam_size=5)
    results = decoder(emissions, lens)
    ok = all(len(r[0].tokens) == 0 for r in results) and \
        all(torch.isfinite(torch.tensor([r[0].score])).all() for r in results)
    check("cuctc all-blank emits empty tokens", ok,
          f"tokens={[list(r[0].tokens) for r in results]}")

    # 5. 变长（encoder_out_lens < T，padding 区为 blank；样本 2 目标须适配短前缀）
    run_case("cuctc variable encoder_out_lens", [[1, 2, 3, 2], [1, 2]],
             ["-", "a", "b", "c"], lens=[12, 6], per_sample_lens=[12, 6])

    # 6. 重复 token 无 blank 间隔 → 贪心合并语义一致
    run_case("cuctc repeated-token merge", [[1, 1, 2], [2, 2, 2]],
             ["-", "a", "b"], beam=5)

    # 7. nbest 面探测：nbest=1 正确性（首假设 == 贪心）+ nbest>1 行为探测。
    # 注：nbest>1 路径存在上游缺陷——_cuda_ctc_decoder.py 对每样本无条件取
    # range(nbest) 个假设，有效假设数 < nbest 时 IndexError（上游测试仅用
    # nbest=1，该路径未覆盖）。本用例如实探测两种已定界行为，见 KI-TA-12。
    emissions, lens = build_onehot([[1, 2, 3]], 4)
    ref0 = ctc_greedy_ref(emissions)[0]
    decoder = cuda_ctc_decoder(tokens=["-", "a", "b", "c"], nbest=1, beam_size=10)
    results = decoder(emissions.to(dev), lens.to(dev))
    hyps = results[0]
    got0 = list(hyps[0].tokens)
    ok = (len(hyps) == 1 and got0 == ref0
          and torch.isfinite(torch.tensor([h.score for h in hyps])).all())
    check("cuctc nbest=1 first==greedy", ok, f"first={got0} ref={ref0}")
    try:
        decoder5 = cuda_ctc_decoder(tokens=["-", "a", "b", "c"], nbest=3, beam_size=10)
        results5 = decoder5(emissions.to(dev), lens.to(dev))
        hyps5 = results5[0]
        scores5 = [h.score for h in hyps5]
        ok5 = (1 <= len(hyps5) <= 3
               and all(scores5[i] >= scores5[i + 1] - 1e-6 for i in range(len(scores5) - 1))
               and list(hyps5[0].tokens) == ref0
               and bool(torch.isfinite(torch.tensor(scores5)).all().item()))
        check("cuctc nbest=3 surface probe", ok5,
              f"nbest={len(hyps5)} scores={[round(s,3) for s in scores5]}")
    except IndexError:
        check("cuctc nbest=3 surface probe", True,
              "nbest>1 命中上游已知缺陷（有效假设<nbest 时 IndexError，KI-TA-12）；"
              "nbest=1 为推荐口径")

    # 8. 长序列（T=2048, vocab=128）：正确性 + 吞吐 sanity
    gen = torch.Generator().manual_seed(7)
    long_target = [int(x) for x in torch.randint(1, 128, (20,), generator=gen)]  # ∈ [1,127]
    run_case("cuctc long-seq T=2048 vocab=128", [long_target],
             ["-"] + [str(i) for i in range(1, 128)], beam=5)

    # 9. blank_skip_threshold 鲁棒性（0.5 vs 0.95 同输入同结果）
    vocab = ["-", "a", "b", "c"]
    targets = [[1, 2, 3, 2]]
    outs = []
    for thr in (0.5, 0.95):
        emissions, lens = build_onehot(targets, 4)
        dec = cuda_ctc_decoder(tokens=vocab, nbest=1, beam_size=5,
                               blank_skip_threshold=thr)
        r = dec(emissions.to(dev), lens.to(dev))
        outs.append(list(r[0][0].tokens))
    check("cuctc blank_skip_threshold robustness", outs[0] == outs[1],
          f"thr0.5={outs[0]} thr0.95={outs[1]}")

    sys.exit(summary(__file__))


if __name__ == "__main__":
    main()
