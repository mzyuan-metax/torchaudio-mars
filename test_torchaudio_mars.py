"""torchaudio-mars 真卡功能测试：扩展加载 / CUCTC GPU 解码（USE_HPCC bitonic 内核路径，
vs 纯 torch CTC 贪心参考）/ wav 往返 / sox effects / kaldi fbank / resample。

判过标准：GPU 解码结果与参考 token 序列一致、数值有限；io/effects 形状与数值正确。
"""
import sys

import torch

RESULTS = []


def check(name, cond, info=""):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {info}", flush=True)


def ctc_greedy_ref(emissions, blank=0):
    """纯 torch CTC 贪心解码参考：argmax 路径去重连续重复、去 blank。"""
    path = emissions.argmax(-1)  # [B, T]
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

    print(f"torchaudio={torchaudio.__version__} torch={torch.__version__} "
          f"device={torch.cuda.get_device_name(0)}", flush=True)
    torch.manual_seed(0)
    dev = "cuda"

    # ---------- 1. 扩展加载 ----------
    try:
        torchaudio._extension._load_lib("libtorchaudio")
        torchaudio._extension._load_lib("libctc_prefix_decoder")
        check("extension load", True, "libtorchaudio + libctc_prefix_decoder")
    except Exception as e:  # noqa: BLE001
        check("extension load", False, f"exception: {e}")
        n_pass = sum(1 for _, ok in RESULTS if ok)
        print(f"\n==== {n_pass}/{len(RESULTS)} PASS ====", flush=True)
        sys.exit(1)

    # ---------- 2. CUCTC GPU 解码 vs 纯 torch 贪心参考 ----------
    try:
        from torchaudio.models.decoder import cuda_ctc_decoder

        vocab = ["-", "a", "b", "c"]  # blank = 0
        decoder = cuda_ctc_decoder(tokens=vocab, beam_size=5)

        # 构造强 one-hot 发射序列：每帧唯一高概率 token（blank 或目标），
        # 目标路径 [3,1,1,2] 每 token 占 2 帧、帧间留 blank 帧
        B, T, N = 2, 12, 4
        targets = [[1, 2, 3, 2], [3, 1, 1, 2]]
        emissions = torch.full((B, T, N), -20.0, device=dev)
        emissions[:, :, 0] = 0.0  # 默认每帧 blank 高概率
        for b in range(B):
            pos = 1
            for tok in targets[b]:
                emissions[b, pos, 0] = -20.0
                emissions[b, pos, tok] = 0.0
                emissions[b, pos + 1, 0] = -20.0
                emissions[b, pos + 1, tok] = 0.0
                pos += 3
        emissions = torch.log_softmax(emissions, -1)
        encoder_out_lens = torch.full((B,), T, dtype=torch.int32, device=dev)

        results = decoder(emissions, encoder_out_lens)
        # 返回 List[List[CUCTCHypothesis]]（每样本 nbest 个假设），取 nbest=1 的首个
        got = [list(r[0].tokens) for r in results]
        ref = ctc_greedy_ref(emissions.cpu(), blank=0)
        ok = (len(results) == B and got == ref
              and all(torch.isfinite(torch.tensor([r[0].score])).all() for r in results))
        check("cuctc gpu decode vs greedy ref", ok, f"got={got} ref={ref}")
    except Exception as e:  # noqa: BLE001
        check("cuctc gpu decode vs greedy ref", False, f"exception: {e}")

    # ---------- 3. wav 往返（io 后端） ----------
    try:
        import tempfile, os, wave
        sr = 16000
        sig = torch.sin(2 * torch.pi * 440 * torch.arange(sr).float() / sr).unsqueeze(0)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "t.wav")
            torchaudio.save(p, sig, sr)
            loaded, sr2 = torchaudio.load(p)
        d = (loaded - sig).abs().max().item()
        check("wav roundtrip", sr2 == sr and loaded.shape == sig.shape and d < 1e-4,
              f"sr={sr2} maxdiff={d:.2e}")
    except Exception as e:  # noqa: BLE001
        check("wav roundtrip", False, f"exception: {e}")

    # ---------- 4. sox effects（speed + gain） ----------
    try:
        import torchaudio.sox_effects as se
        sig2 = torch.sin(2 * torch.pi * 440 * torch.arange(16000).float() / 16000).unsqueeze(0)
        out, sr3 = se.apply_effects_tensor(sig2, 16000, [["speed", "0.8"], ["gain", "-3"]])
        # sox speed=0.8：输出采样率 16000*0.8=12800；长度行为以实现为准，只验有限性
        ok = out.shape[0] == 1 and out.shape[1] > 0 and sr3 == 12800 and torch.isfinite(out).all()
        check("sox effects speed/gain", ok, f"out_shape={tuple(out.shape)} sr={sr3}")
    except Exception as e:  # noqa: BLE001
        check("sox effects speed/gain", False, f"exception: {e}")

    # ---------- 5. kaldi fbank（CPU 合规特征） ----------
    try:
        import torchaudio.compliance.kaldi as kaldi
        feats = kaldi.fbank(sig2, num_mel_bins=23, sample_frequency=16000)
        ok = feats.shape[0] > 0 and feats.shape[1] == 23 and torch.isfinite(feats).all()
        check("kaldi fbank", ok, f"shape={tuple(feats.shape)}")
    except Exception as e:  # noqa: BLE001
        check("kaldi fbank", False, f"exception: {e}")

    # ---------- 6. resample（functional） ----------
    try:
        import torchaudio.functional as F_audio
        rs = F_audio.resample(sig2, 16000, 8000)
        ok = rs.shape[1] == 8000 and torch.isfinite(rs).all()
        check("functional.resample", ok, f"shape={tuple(rs.shape)}")
    except Exception as e:  # noqa: BLE001
        check("functional.resample", False, f"exception: {e}")

    n_pass = sum(1 for _, ok in RESULTS if ok)
    print(f"\n==== {n_pass}/{len(RESULTS)} PASS ====", flush=True)
    sys.exit(0 if n_pass == len(RESULTS) else 1)


if __name__ == "__main__":
    main()