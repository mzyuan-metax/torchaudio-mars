# torchaudio-mars

[中文版](README_CN.md)

## 1. Overview

**torchaudio** is the audio library for PyTorch: audio I/O, datasets, speech
processing functions, and transforms — built on PyTorch operations with
autograd-friendly, tensor-first design. This repository is the **Mars HTHPCC
(hpcc) source port** of torchaudio: it keeps the upstream algorithms and APIs
intact, adapts the build to the hpcc toolchain (`htcc` compiler + `cu-bridge`
CUDA compatibility layer), and has been compiled and functionally verified on
real Mars GPUs.

- Upstream source: [pytorch/audio](https://github.com/pytorch/audio) (tag 2.4.1, BSD-2-Clause)
- This port: [mzyuan-metax/torchaudio-mars](https://github.com/mzyuan-metax/torchaudio-mars)

### Versions

| Upstream version | Branch | Status | Notes |
|---|---|---|---|
| 2.4.1 | `main` | Supported, verified on real Mars GPU | Port baseline + Mars adaptation; full functional test loop (`mars/tests/`) |
| 2.4.1 | `2.4.1` | Supported, verified on real Mars GPU | Version branch, same tree as `main` (version-scoped docs) |

## 2. Features

**Supported**:
- Full upstream feature surface: audio I/O (wav via sox backend and torio
  ffmpeg backend; flac/aac/ogg via torio), datasets, transforms, functional
  operators, kaldi-compliance features, CUCTC GPU decoding;
- CUCTC GPU decoding (`libctc_prefix_decoder`, Mars GPU bitonic kernel path):
  token sequences exactly match the pure-torch CTC greedy reference (10/10
  checks incl. variable lengths, all-blank, repeated-token, nbest, long
  sequences);
- All native extensions built (8 `.so` + torio package);
- wav roundtrip within reference precision; sox effects verified against the
  real `sox` CLI oracle (322/330 upstream tests).

**Unsupported / known limitations**:
- sox effects / sox io backend require a real `libsox.so` in the environment
  (the in-repo `libsox.so` is a link-only stub; calling it segfaults);
- mp3 encoding unavailable (SDK ffmpeg lacks libmp3lame; the environment sox
  build lacks flac/mp3/vorbis format libs — flac/aac/ogg work via torio);
- `frechet_distance` / `rtf_evd` / `rtf_power` / `mvdr_weights_*` unavailable
  (platform PyTorch CPU build lacks LAPACK; GPU `eig` needs MAGMA);
- video decoding extensions (pyav/torchcodec backends) not built;
- OpenMP-disabled build (cmake 4.x compatibility; CPU kernels lack OpenMP
  parallelism, torch-side threading unaffected);
- `datasets` / `pipelines` / `utils.download*` need network (not exercised
  offline).

## 3. Functionality

Core capabilities:

- **Audio I/O**: `torchaudio.load/save/info`; sox backend (wav and sox-native
  formats) and torio ffmpeg backend (flac/aac/ogg write, stream read/write via
  `StreamReader`/`StreamWriter`); slicing (`frame_offset`/`num_frames`),
  multi-channel, int16 encoding;
- **Transforms & functional**: resample, spectrogram/inverse, mel/fbank
  features, biquad filtering family, time/pitch manipulation, VAD, RNNT loss
  and forced alignment, phase vocoder, Griffin-Lim;
- **Kaldi compliance**: `fbank`/`mfcc`/`spectrogram` with kaldi-compatible
  framing and mel warping;
- **CUCTC GPU decoding**: `cuda_ctc_decoder` for CTC beam search on Mars GPU.

Test coverage (real Mars GPU; reproducible via `mars/tests/run_all.sh`):

- **Operators**: CUCTC GPU decoding 10/10 checks + CPU operator surface 51/51
  checks passed; 5 linalg-family items unsupported (platform PyTorch lacks
  CPU LAPACK — platform constraint, not a port gap); operator coverage
  61/66 = 92.4%. Details: [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)
- **Function API**: 118/124 = 95.2% support rate (74 behavior-level deep +
  44 reachability-level surface; 6 unsupported with concrete reasons; 65
  env-limited items excluded from the denominator). Details:
  [mars/reports/api-coverage.md](mars/reports/api-coverage.md)
- Upstream test-suite subset on real hardware: 3169 tests passed; all failure
  categories attributed to environment/platform constraints (soundfile backend
  absent, kaldi binary oracles absent, platform LAPACK/MAGMA, encoding
  surface, GPU strict-tolerance assertions) — per-module breakdown in
  [AGENTS.md](AGENTS.md) §6.

## 4. Prompt

```text
Detect the Mars HTHPCC environment (HPCC_PATH / htcc / idle GPU / venv+torch /
real libsox.so) → git clone https://github.com/mzyuan-metax/torchaudio-mars.git
→ build per mars/QUICK_START.md (USE_OPENMP=0, TORCHAUDIO_SOX_SRC_DIR for
offline sox) → pip install --no-index --find-links <wheels-dir>
dist/torchaudio-*.whl → bash mars/tests/run_all.sh (real-hardware verification)
→ python mars/samples/cuctc_gpu_decode_demo/run_demo.py (demo)
```

Full version with constraints: [mars/PROMPT.md](mars/PROMPT.md)

## 5. Build

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export USE_OPENMP=0
export TORCHAUDIO_SOX_SRC_DIR=/path/to/sox-14.4.2
python setup.py bdist_wheel
```

Full environment, dependencies, and real-hardware notes:
[mars/QUICK_START.md](mars/QUICK_START.md) and [AGENTS.md](AGENTS.md) §4.

## 6. Verification

```bash
pip install --no-index --find-links <wheels-dir> dist/torchaudio-*.whl
bash mars/tests/run_all.sh
CUDA_VISIBLE_DEVICES=1 python test_torchaudio_mars.py
```

Test conditions: real Mars GPU; sox items need a real `libsox.so` in the
environment. Per-item criteria and measured data: [AGENTS.md](AGENTS.md) §6;
detailed verification usage: [mars/QUICK_START.md](mars/QUICK_START.md) §3.

## 7. Run (Demo)

```bash
source mars/tests/env_mars.sh
python mars/samples/cuctc_gpu_decode_demo/run_demo.py
```

Demo case list: [mars/samples/README.md](mars/samples/README.md). Usage
notes and package-name details: [mars/QUICK_START.md](mars/QUICK_START.md) §4.

## 8. Requirements

- **Hardware**: Mars GPU (verified on a 2-card Mars machine; single-card
  testing);
- **Software**: HTHPCC SDK ≥ 3.10.2.6 (with `htcc`, `tools/cu-bridge`,
  `ffmpeg/`), matching kernel driver; cmake ≥ 3.15 (4.x needs `USE_OPENMP=0`),
  ninja; Python 3.12 venv;
- **Key dependencies**:

| Dependency | Version | Notes |
|---|---|---|
| [pytorch-mars](https://github.com/mzyuan-metax/pytorch-mars) | 2.13 | Mars PyTorch (prerequisite) |
| sox | 14.4.2 | source build → real `libsox.so` in environment |
| ffmpeg | SDK-bundled | `$HPCC_PATH/ffmpeg/` (torio backend) |

- Exact pins: [mars/requirements.txt](mars/requirements.txt); offline
  installer: [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh).

## 9. Release

- Tag `v2.4.1` with prebuilt wheel attachment — see the
  [Releases](../../releases) page;
- License: [LICENSE](LICENSE) (BSD-2-Clause, upstream license retained). If
  this project helps your research, please cite the original work:

```bibtex
@article{yang2021torchaudio,
  title={TorchAudio: Building Blocks for Audio and Speech Processing},
  author={Yao-Yuan Yang and others},
  journal={arXiv preprint arXiv:2110.15018},
  year={2021}
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
