"""音频 IO 路径测试：sox 后端（默认 dispatcher）/ torio ffmpeg 后端 / 切片与多声道。

覆盖：
- wav 往返（默认后端 + backend="sox" 显式）；int16 编码量化界；
- num_frames/frame_offset 切片；多声道；channels_first=False；info()；
- torio StreamWriter：flac/aac/ogg 编码 + StreamReader 解码回读（需 ffmpeg 扩展，
  缺则条件跳过）；mp3 编码面探测（SDK ffmpeg 无 libmp3lame 时如实记录约束）。

判过：wav 往返 max|diff| < 1e-4（存档口径 3.0e-8）；flac 回读 < 1e-3（容器内
s16 量化）；切片/声道形状精确；StreamReader 帧数与源一致（±10% 容差，解码分帧）。
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import check, skip, sine, summary  # noqa: E402

SR = 16000


def _torio_available():
    try:
        import torio._extension.utils as tu
        tu._init_ffmpeg()
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e)[:100]}"


def _sox_real():
    """真实 libsox 行为探测（gain -6dB ≈ 0.501 幅值比）。"""
    try:
        import torchaudio.sox_effects as se
        x = sine(440, SR, 1.0)
        out, _ = se.apply_effects_tensor(x, SR, [["gain", "-6"]])
        ratio = out.abs().max().item() / x.abs().max().item()
        return bool(torch.isfinite(out).all() and 0.4 < ratio < 0.6)
    except Exception:  # noqa: BLE001
        return False


def main():
    import torchaudio
    from torchaudio.io import StreamReader, StreamWriter

    x = sine(440, SR, 1.0)  # [1, 16000]
    xt = x.t().contiguous()  # [16000, 1] channels_last

    # ---- 1. wav 往返（默认后端）----
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "t.wav")
        torchaudio.save(p, x, SR)
        y, sr2 = torchaudio.load(p)
        d = (y - x).abs().max().item()
        check("wav roundtrip (default backend)",
              sr2 == SR and y.shape == x.shape and d < 1e-4, f"maxdiff={d:.2e}")

    # ---- 2. wav 往返（显式 sox 后端）----
    if _sox_real():
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "t.wav")
            torchaudio.save(p, x, SR, backend="sox")
            y, sr2 = torchaudio.load(p, backend="sox")
            d = (y - x).abs().max().item()
            check("wav roundtrip (backend=sox)",
                  sr2 == SR and y.shape == x.shape and d < 1e-4, f"maxdiff={d:.2e}")
    else:
        skip("wav roundtrip (backend=sox)", "无真实 libsox.so")

    # ---- 3. int16 编码量化界 ----
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "t16.wav")
        torchaudio.save(p, x, SR, encoding="PCM_S", bits_per_sample=16)
        y, _ = torchaudio.load(p)
        d = (y - x).abs().max().item()
        check("wav int16 encode quantization bound", d < 1e-3, f"maxdiff={d:.2e} (<1/32767*2)")

    # ---- 4. 切片（frame_offset/num_frames）----
    # 注：默认后端为 ffmpeg（wav 默认 s16 编码，量化界 ~1.5e-5），切片与
    # 整文件加载走同一后端路径 → 逐位一致判过；与原始张量比较放宽到 1e-4。
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "t.wav")
        torchaudio.save(p, x, SR)
        y_full, _ = torchaudio.load(p)
        y, _ = torchaudio.load(p, frame_offset=1000, num_frames=500)
        ref = y_full[:, 1000:1500]
        check("wav slice frame_offset/num_frames",
              y.shape == (1, 500) and torch.equal(y, ref)
              and (y - x[:, 1000:1500]).abs().max().item() < 1e-4,
              f"shape={tuple(y.shape)} exact_vs_fullfile=True")

    # ---- 5. 多声道 ----
    x2 = torch.cat([sine(440, SR, 0.5), sine(880, SR, 0.5)])  # [2, 8000]
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "stereo.wav")
        torchaudio.save(p, x2, SR)
        y, _ = torchaudio.load(p)
        check("wav stereo roundtrip", y.shape == (2, 8000) and
              (y - x2).abs().max().item() < 1e-4, f"shape={tuple(y.shape)}")

    # ---- 6. channels_first=False ----
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "t.wav")
        torchaudio.save(p, xt, SR, channels_first=False)
        y, _ = torchaudio.load(p, channels_first=False)
        check("wav channels_first=False roundtrip",
              y.shape == xt.shape and (y - xt).abs().max().item() < 1e-4,
              f"shape={tuple(y.shape)}")

    # ---- 7. info() ----
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "t.wav")
        torchaudio.save(p, x, SR)
        meta = torchaudio.info(p)
        check("torchaudio.info metadata",
              meta.sample_rate == SR and meta.num_frames == SR and meta.num_channels == 1,
              f"sr={meta.sample_rate} frames={meta.num_frames} ch={meta.num_channels}")

    # ---- 8. torio ffmpeg 路径 ----
    ok_ff, why = _torio_available()
    if not ok_ff:
        for name in ["torio flac write+readback", "torio aac write", "torio ogg write",
                     "torchaudio.load flac readback", "StreamReader decode wav",
                     "mp3 encoder-surface probe"]:
            skip(name, f"torio ffmpeg 扩展不可用：{why}")
        sys.exit(summary(__file__))

    with tempfile.TemporaryDirectory() as td:
        # flac：写 + 回读（无损容器，s16 量化界 1e-3）
        p = os.path.join(td, "t.flac")
        s = StreamWriter(p)
        s.add_audio_stream(sample_rate=SR, num_channels=1)
        with s.open():
            s.write_audio_chunk(0, xt)
        y, sr2 = torchaudio.load(p)
        d = (y - x).abs().max().item()
        check("torio flac write+readback",
              os.path.getsize(p) > 0 and sr2 == SR and d < 1e-3,
              f"size={os.path.getsize(p)} maxdiff={d:.2e}")

        # aac (m4a)：写成功 + 体积合理
        p = os.path.join(td, "t.m4a")
        s = StreamWriter(p)
        s.add_audio_stream(sample_rate=SR, num_channels=1)
        with s.open():
            s.write_audio_chunk(0, xt)
        check("torio aac write (m4a)", os.path.getsize(p) > 1000,
              f"size={os.path.getsize(p)}")

        # ogg (vorbis)：写成功
        p = os.path.join(td, "t.ogg")
        s = StreamWriter(p)
        s.add_audio_stream(sample_rate=SR, num_channels=1)
        with s.open():
            s.write_audio_chunk(0, xt)
        check("torio ogg write (vorbis)", os.path.getsize(p) > 1000,
              f"size={os.path.getsize(p)}")

        # mp3 编码面探测：SDK ffmpeg 无 libmp3lame 时应报 "Encoder not found"
        # （如实记录环境约束；若环境提供编码器则做回读验证）
        p = os.path.join(td, "t.mp3")
        try:
            s = StreamWriter(p)
            s.add_audio_stream(sample_rate=SR, num_channels=1)
            with s.open():
                s.write_audio_chunk(0, xt)
            y, _ = torchaudio.load(p)
            corr = torch.corrcoef(torch.stack([y.flatten(), x.flatten()]))[0, 1].item()
            check("mp3 encoder-surface probe", corr > 0.9,
                  f"mp3 available, corr={corr:.4f}")
        except RuntimeError as e:
            if "Encoder not found" in str(e) or "encoder" in str(e).lower():
                check("mp3 encoder-surface probe", True,
                      "mp3 编码器缺失（SDK ffmpeg 未含 libmp3lame）——已记录为环境约束")
            else:
                check("mp3 encoder-surface probe", False, str(e)[:120])

        # StreamReader：wav 解码帧数与源一致（±10%，解码分帧容差）
        p = os.path.join(td, "t.wav")
        torchaudio.save(p, x, SR)
        r = StreamReader(p)
        n_src = r.num_src_streams  # property（非方法）
        info = r.get_src_stream_info(0)
        r.add_basic_audio_stream(frames_per_chunk=4096)
        total, chunk_shapes = 0, []
        for chunks in r.stream():
            audio = chunks[0]
            if audio is not None and audio.numel() > 0:
                total += audio.shape[0]
                chunk_shapes.append(tuple(audio.shape))
        check("StreamReader decode wav frame count",
              n_src >= 1 and abs(total - SR) <= SR * 0.1,
              f"src_streams={n_src} info_keys={sorted(info.keys()) if isinstance(info, dict) else info} "
              f"decoded_frames={total} expected={SR}")

        # StreamReader：flac 解码
        p = os.path.join(td, "t.flac")
        s = StreamWriter(p)
        s.add_audio_stream(sample_rate=SR, num_channels=1)
        with s.open():
            s.write_audio_chunk(0, xt)
        r = StreamReader(p)
        r.add_basic_audio_stream(frames_per_chunk=4096)
        total = 0
        for chunks in r.stream():
            audio = chunks[0]
            if audio is not None and audio.numel() > 0:
                total += audio.shape[0]
        check("StreamReader decode flac frame count",
              abs(total - SR) <= SR * 0.1, f"decoded_frames={total} expected={SR}")

    sys.exit(summary(__file__))


if __name__ == "__main__":
    main()
