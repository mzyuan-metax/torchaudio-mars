"""torchaudio 公开 API 面清点与分级冒烟。

分级口径（与 mars/reports/api-coverage.md 一致）：
- DEEP：已被 mars/tests 深度验证（数值/行为断言，见 test_cuctc/test_io/
  test_sox_effects/test_ops_cpu 的 check 名单）；
- SURFACE：可导入 + 可调用 + 签名可内省（不执行业务调用——避免副作用/资产依赖）；
- GAP：确认缺口（不支持——原因具体：平台 torch 无 CPU LAPACK 的 linalg 族、
  编码面受限的 apply_codec），计入覆盖率分母；
- ENV_LIMITED：环境受限未实测（网络下载类 datasets/pipelines、flashlight-text
  依赖的 CPU ctc_decoder、kaldi_io 资产依赖）——如实记录，不计入分母。

输出逐行 `[API] family=... name=... status=... note=...` 供报告生成解析。
"""
import inspect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import summary  # noqa: E402

# ---- 深度验证名单（与测试脚本 check 名一致）----
DEEP_FUNCTIONAL = {
    "resample", "gain", "mu_law_encoding", "mu_law_decoding", "amplitude_to_DB",
    "DB_to_amplitude", "spectrogram", "inverse_spectrogram", "speed", "pitch_shift",
    "detect_pitch_frequency", "vad", "rnnt_loss", "forced_align", "merge_tokens",
    "edit_distance", "add_noise", "compute_deltas", "sliding_window_cmn", "create_dct",
    "melscale_fbanks", "linear_fbanks", "preemphasis", "deemphasis", "lowpass_biquad",
    "highpass_biquad", "allpass_biquad", "bandpass_biquad", "band_biquad",
    "bandreject_biquad", "bass_biquad", "treble_biquad", "equalizer_biquad",
    "deemph_biquad", "riaa_biquad", "dcshift", "contrast", "overdrive", "dither",
    "flanger", "phaser", "convolve", "fftconvolve", "mask_along_axis",
    "mask_along_axis_iid", "phase_vocoder", "griffinlim", "psd",
}
DEEP_TRANSFORMS = {
    "Resample", "Speed", "AmplitudeToDB", "MelScale", "MFCC", "Spectrogram",
    "MuLawEncoding", "ComputeDeltas", "TimeStretch", "Fade", "Vol",
}
DEEP_KALDI = {"fbank", "mfcc", "spectrogram", "mel_scale", "inverse_mel_scale",
              "vtln_warp_freq"}
DEEP_IO = {"load", "save", "info", "StreamReader", "StreamWriter"}
DEEP_SOX = {"apply_effects_tensor", "apply_effects_file", "effect_names"}
DEEP_DECODER = {"cuda_ctc_decoder"}

# ---- 确认缺口名单（不支持——原因具体，计入分母）----
GAP_FUNCTIONAL = {
    "frechet_distance": "平台 torch CPU 无 LAPACK（torch.linalg 不可用）",
    "rtf_evd": "平台 torch CPU 无 LAPACK（且 GPU 侧 eig 需 MAGMA，构建未含）",
    "rtf_power": "平台 torch CPU 无 LAPACK（torch.linalg 不可用）",
    "mvdr_weights_rtf": "平台 torch CPU 无 LAPACK（torch.linalg 不可用）",
    "mvdr_weights_souden": "平台 torch CPU 无 LAPACK（torch.linalg 不可用）",
    "apply_codec": "sox 构建无 flac/mp3 格式库 + SDK ffmpeg 无 mp3 编码器",
}
# ---- 环境受限名单（网络/依赖受限未实测，不计分母）----
ENV_KALDI_IO = "kaldi ark/scp 读取需对应格式资产（本环境未提供）"


def emit(family, name, status, note=""):
    print(f"[API] family={family} name={name} status={status} note={note}", flush=True)


def surface_check(family, obj, name):
    """SURFACE 判据：可调用 + 签名/文档可内省。返回 (surf, fail) 计数对。"""
    try:
        if inspect.isclass(obj):
            inspect.signature(obj.__init__)
        else:
            inspect.signature(obj)
        emit(family, name, "SURFACE")
        return 1, 0
    except Exception as e:  # noqa: BLE001
        emit(family, name, "FAIL", f"introspect error: {e}")
        return 0, 1


def main():
    import torchaudio
    import torchaudio.functional as F
    import torchaudio.transforms as T
    import torchaudio.compliance.kaldi as K
    import torchaudio.sox_effects as SE
    import torchaudio.io as TIO

    n_deep = n_surf = n_env = n_gap = n_fail = 0

    # ---- functional ----
    for name in sorted(n for n in dir(F)
                       if not n.startswith("_") and callable(getattr(F, n))):
        if name in DEEP_FUNCTIONAL:
            emit("functional", name, "DEEP"); n_deep += 1
        elif name in GAP_FUNCTIONAL:
            emit("functional", name, "GAP", GAP_FUNCTIONAL[name]); n_gap += 1
        else:
            a, b = surface_check("functional", getattr(F, name), name); n_surf += a; n_fail += b

    # ---- transforms ----
    for name in sorted(n for n in dir(T)
                       if not n.startswith("_") and inspect.isclass(getattr(T, n))):
        if name in DEEP_TRANSFORMS:
            emit("transforms", name, "DEEP"); n_deep += 1
        else:
            a, b = surface_check("transforms", getattr(T, name), name); n_surf += a; n_fail += b

    # ---- compliance.kaldi ----
    for name in sorted(n for n in dir(K)
                       if not n.startswith("_") and callable(getattr(K, n))
                       and not inspect.ismodule(getattr(K, n))):
        if name in ("Tensor", "Tuple"):
            continue
        if name in DEEP_KALDI:
            emit("kaldi", name, "DEEP"); n_deep += 1
        else:
            a, b = surface_check("kaldi", getattr(K, name), name); n_surf += a; n_fail += b

    # ---- sox_effects ----
    for name in sorted(n for n in dir(SE)
                       if not n.startswith("_") and callable(getattr(SE, n))):
        if name in DEEP_SOX:
            emit("sox_effects", name, "DEEP"); n_deep += 1
        else:
            a, b = surface_check("sox_effects", getattr(SE, name), name); n_surf += a; n_fail += b

    # ---- io / 顶层 ----
    for name in sorted(DEEP_IO):
        emit("io", name, "DEEP"); n_deep += 1
    for name in ["list_audio_backends", "get_audio_backend", "set_audio_backend",
                 "version", "git_version", "AudioMetaData"]:
        obj = getattr(torchaudio, name, None)
        if obj is None:
            emit("toplevel", name, "FAIL", "missing"); n_fail += 1
        elif inspect.ismodule(obj):
            # torchaudio.version 为子模块（非可调用 API）——存在性即达
            emit("toplevel", name, "SURFACE", "module attribute"); n_surf += 1
        elif isinstance(obj, str):
            # torchaudio.git_version 为常量字符串——存在性+类型即达
            emit("toplevel", name, "SURFACE", f"constant ({obj!r})"); n_surf += 1
        else:
            a, b = surface_check("toplevel", obj, name); n_surf += a; n_fail += b

    # ---- models.decoder ----
    emit("decoder", "cuda_ctc_decoder", "DEEP"); n_deep += 1
    emit("decoder", "ctc_decoder", "ENV_LIMITED",
         "依赖 flashlight-text 包（环境未提供）"); n_env += 1

    # ---- datasets / pipelines / utils / kaldi_io（环境受限族）----
    import torchaudio.datasets as DS
    import torchaudio.pipelines as P
    import torchaudio.utils as U
    import torchaudio.kaldi_io as KI
    ds_names = sorted(n for n in dir(DS) if not n.startswith("_"))
    for name in ds_names:
        emit("datasets", name, "ENV_LIMITED", "需网络下载语料（离线环境）"); n_env += 1
    for name in sorted(n for n in dir(P) if not n.startswith("_")
                       and inspect.isclass(getattr(P, n))):
        emit("pipelines", name, "ENV_LIMITED", "get_* 需网络下载模型权重"); n_env += 1
    for name in ["download", "download_asset"]:
        emit("utils", name, "ENV_LIMITED", "需网络"); n_env += 1
    for name in sorted(n for n in dir(KI) if not n.startswith("_")
                       and callable(getattr(KI, n)) and not inspect.ismodule(getattr(KI, n))):
        emit("kaldi_io", name, "ENV_LIMITED", ENV_KALDI_IO); n_env += 1

    # ---- 汇总（RESULT 行供 run_all.sh 聚合：deep+surface 计 pass，env 计 skip，
    # gap=确认缺口计 gap 字段——不支持项不是测试失败，不计 fail）----
    total = n_deep + n_surf + n_env + n_gap
    print(f"API_INVENTORY deep={n_deep} surface={n_surf} gap={n_gap} "
          f"env_limited={n_env} total={total} fail={n_fail}", flush=True)
    print(f"RESULT {os.path.basename(__file__)} pass={n_deep + n_surf} "
          f"fail={n_fail} skip={n_env} gap={n_gap}", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
