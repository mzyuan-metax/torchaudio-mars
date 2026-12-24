"""环境探针：版本口径 / 扩展加载 / 真实 libsox 核验 / GPU 可用性。

判过：torchaudio 版本含 mars 标识；核心扩展加载无异常；libsox 报告
REAL/STUB/MISSING（REAL 为 sox 项判过前提）；GPU 设备可见。
本脚本不判 GPU 算子（见 test_cuctc.py），CPU 环境亦可运行。
"""
import ctypes
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import check, skip, summary, sanitize  # noqa: E402


def main():
    import torch
    import torchaudio

    ver = torchaudio.__version__
    check("torchaudio version has mars suffix", "mars" in ver, f"version={ver}")
    check("torch import ok", True, f"torch={torch.__version__}")

    # ---- 扩展加载（核心 4 件 + sox/torio 条件项）----
    from torchaudio._extension import _load_lib
    core = ["libtorchaudio", "libctc_prefix_decoder", "_torchaudio", "pybind11_prefixctc"]
    for lib in core:
        try:
            _load_lib(lib)
            check(f"extension load {lib}", True)
        except Exception as e:  # noqa: BLE001
            check(f"extension load {lib}", False, f"{type(e).__name__}: {e}")

    # libtorchaudio_sox：加载成功仅代表链接面 OK，真实性下面行为核验
    try:
        _load_lib("libtorchaudio_sox")
        check("extension load libtorchaudio_sox", True)
    except Exception as e:  # noqa: BLE001
        skip("extension load libtorchaudio_sox", f"{type(e).__name__}: {e}")

    # torio ffmpeg 扩展（须 LD_LIBRARY_PATH 含 SDK ffmpeg + xcb 库）
    try:
        from torchaudio.io import StreamReader  # noqa: F401
        import torio._extension.utils as tu
        tu._init_ffmpeg()
        check("torio ffmpeg extension init", True)
    except Exception as e:  # noqa: BLE001
        skip("torio ffmpeg extension init",
             f"{type(e).__name__}: {str(e)[:120]}（需 SDK ffmpeg 库 + xcb 库在 LD_LIBRARY_PATH）")

    # ---- 真实 libsox 核验（stub 陷阱）----
    # 行为判据：gain 效应改变幅值且输出有限；stub（全函数返回 -1/NULL）会异常或输出异常。
    sox_state = "MISSING"
    try:
        import torchaudio.sox_effects as se
        x = torch.sin(2 * 3.14159 * 440 * torch.arange(16000).float() / 16000).unsqueeze(0)
        out, sr = se.apply_effects_tensor(x, 16000, [["gain", "-6"]])
        ratio = out.abs().max().item() / x.abs().max().item()
        if torch.isfinite(out).all() and 0.4 < ratio < 0.6:  # -6dB ≈ 0.501
            sox_state = "REAL"
        else:
            sox_state = "SUSPECT"
    except Exception as e:  # noqa: BLE001
        sox_state = f"MISSING ({type(e).__name__})"
    check("libsox real-library behavior probe", sox_state == "REAL", f"state={sox_state}")
    if sox_state != "REAL":
        skip("sox-dependent tests prerequisite",
             "无真实 libsox.so（仓库内为链接 stub）；sox 项将跳过")

    # ---- GPU 可用性（仅报告，不判算子）----
    if torch.cuda.is_available():
        dev = torch.cuda.get_device_name(0)
        check("cuda device visible", True, f"device={sanitize(dev)}")
    else:
        skip("cuda device visible",
             "探针以 CPU 模式运行（run_all 设计）；GPU 可见性与解码由 test_cuctc 覆盖")

    sys.exit(summary(__file__))


if __name__ == "__main__":
    main()
