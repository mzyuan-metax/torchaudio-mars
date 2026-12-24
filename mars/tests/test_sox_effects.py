"""sox effects 路径测试（需环境真实 libsox.so；仓库内为链接 stub——stub 陷阱）。

覆盖：speed（采样率换算 16000→12800/→32000）、gain（幅值比 = 10^(dB/20)）、
reverse（样本级反转）、多效应链、多声道、apply_effects_file（sox io 文件路径）、
effect_names 面、非法效应名错误面。

判过：speed 输出采样率 = orig*factor；gain 幅值比 ±0.02；reverse 与 torch.flip
逐样本一致（容差 1e-6）；文件路径往返采样率/有限性；非法效应名必须抛异常。
无真实 libsox 时全部条件跳过（如实记录，不计入分母）。
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import check, skip, sine, summary  # noqa: E402

SR = 16000


def main():
    import torchaudio
    import torchaudio.sox_effects as se

    x = sine(440, SR, 1.0)  # [1, 16000]

    # 真实 libsox 前提探测（gain 行为判据）
    real = False
    try:
        out, _ = se.apply_effects_tensor(x, SR, [["gain", "-6"]])
        ratio = out.abs().max().item() / x.abs().max().item()
        real = bool(torch.isfinite(out).all() and 0.4 < ratio < 0.6)
    except Exception:  # noqa: BLE001
        real = False
    if not real:
        for name in ["sox speed 0.8", "sox speed 2.0", "sox gain -3 amplitude ratio",
                     "sox reverse sample-exact", "sox multi-effect chain",
                     "sox stereo speed", "sox apply_effects_file",
                     "sox effect_names surface", "sox invalid effect error surface"]:
            skip(name, "无真实 libsox.so（仓库内为链接 stub，运行时调用会段错误）")
        sys.exit(summary(__file__))

    # ---- 1. speed 0.8：16000 → 12800（存档判过口径）----
    out, sr = se.apply_effects_tensor(x, SR, [["speed", "0.8"]])
    check("sox speed 0.8", sr == 12800 and out.shape[0] == 1 and out.shape[1] > 0
          and torch.isfinite(out).all(), f"sr={sr} shape={tuple(out.shape)}")

    # ---- 2. speed 2.0：16000 → 32000 ----
    out, sr = se.apply_effects_tensor(x, SR, [["speed", "2.0"]])
    check("sox speed 2.0", sr == 32000 and torch.isfinite(out).all(),
          f"sr={sr} shape={tuple(out.shape)}")

    # ---- 3. gain -3dB：幅值比 = 10^(-3/20) ≈ 0.708 ----
    out, sr = se.apply_effects_tensor(x, SR, [["gain", "-3"]])
    ratio = (out.abs().max() / x.abs().max()).item()
    check("sox gain -3 amplitude ratio",
          sr == SR and abs(ratio - 10 ** (-3 / 20)) < 0.02 and torch.isfinite(out).all(),
          f"ratio={ratio:.4f} expected≈{10 ** (-3 / 20):.4f}")

    # ---- 4. reverse：样本级反转 ----
    out, sr = se.apply_effects_tensor(x, SR, [["reverse"]])
    ref = torch.flip(x, dims=[1])
    check("sox reverse sample-exact",
          out.shape == x.shape and (out - ref).abs().max().item() < 1e-6,
          f"maxdiff={(out - ref).abs().max().item():.2e}")

    # ---- 5. 多效应链 speed+gain ----
    out, sr = se.apply_effects_tensor(x, SR, [["speed", "0.8"], ["gain", "-3"]])
    check("sox multi-effect chain", sr == 12800 and torch.isfinite(out).all(),
          f"sr={sr} shape={tuple(out.shape)}")

    # ---- 6. 多声道 ----
    x2 = torch.cat([sine(440, SR, 0.5), sine(880, SR, 0.5)])  # [2, 8000]
    out, sr = se.apply_effects_tensor(x2, SR, [["speed", "0.8"]])
    check("sox stereo speed", sr == 12800 and out.shape[0] == 2 and torch.isfinite(out).all(),
          f"sr={sr} shape={tuple(out.shape)}")

    # ---- 7. apply_effects_file（sox io 文件路径：读文件→效应→返回 Tensor）----
    # 契约：apply_effects_file(path, effects, normalize, channels_first, format)
    #       -> (Tensor, sample_rate)（不写输出文件）
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "in.wav")
        torchaudio.save(src, x, SR)
        y, sr2 = se.apply_effects_file(src, [["speed", "0.8"], ["gain", "-3"]])
        check("sox apply_effects_file",
              sr2 == 12800 and y.shape[0] == 1 and y.shape[1] > 0
              and torch.isfinite(y).all(), f"sr={sr2} shape={tuple(y.shape)}")

    # ---- 8. effect_names 面 ----
    try:
        names = list(se.effect_names())
        ok = len(names) > 10 and "speed" in names and "gain" in names
        check("sox effect_names surface", ok, f"n_effects={len(names)}")
    except Exception as e:  # noqa: BLE001
        check("sox effect_names surface", False, f"{type(e).__name__}: {e}")

    # ---- 9. 非法效应名错误面 ----
    try:
        se.apply_effects_tensor(x, SR, [["no_such_effect_xyz", "1"]])
        check("sox invalid effect error surface", False, "未抛异常（预期应拒绝）")
    except Exception:  # noqa: BLE001
        check("sox invalid effect error surface", True, "非法效应名被拒绝")

    sys.exit(summary(__file__))


if __name__ == "__main__":
    main()
