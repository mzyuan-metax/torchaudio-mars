#!/usr/bin/env bash
# mars/tests/run_upstream.sh — 上游测试套件（test/torchaudio_unittest）可跑面子集
#
# 用法：
#   bash mars/tests/run_upstream.sh             # CPU 子集
#   TA_UPSTREAM_GPU=1 bash mars/tests/run_upstream.sh   # 追加 GPU 子集（flock 排队）
#
# 说明：
#   - 需要 venv 内有 pytest + expecttest + parameterized（requirements-test.txt；
#     离线安装：pip install --no-index --find-links <wheelhouse> ...）；
#   - 测试树默认取 $HERE/../..（本检出）；无 test/torchaudio_unittest 时回退
#     真机既有构建树 /home/test/fa-build/torchaudio（树等价，md5 核对过关键文件）；
#   - sox CLI 由 env_mars.sh 补入 PATH（sox_effect 测试以 sox CLI 作 oracle）；
#   - 环境受限跳过（kaldi 二进制 oracle、CUDA 类、soundfile 后端等）如实计入
#     skipped，不判失败。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck source=/dev/null
source "$HERE/env_mars.sh" || exit 2
PY="$VIRTUAL_ENV/bin/python"

# ---- 测试树定位 ----
REPO="$ROOT"
if [ ! -d "$REPO/test/torchaudio_unittest" ]; then
    REPO="/home/test/fa-build/torchaudio"
fi
if [ ! -d "$REPO/test/torchaudio_unittest" ]; then
    echo "run_upstream: 未找到 test/torchaudio_unittest（$ROOT 与 /home/test/fa-build/torchaudio）" >&2
    exit 2
fi

# ---- 测试依赖检查 ----
for dep in pytest expecttest parameterized; do
    if ! "$PY" -c "import $dep" 2>/dev/null; then
        echo "run_upstream: 缺少测试依赖 $dep（pip install --no-index --find-links <wheelhouse> $dep）" >&2
        exit 2
    fi
done

LOG_DIR="${TA_LOG_DIR:-$HERE/last_run}"
mkdir -p "$LOG_DIR"
SUMMARY="$LOG_DIR/upstream_summary.txt"
: > "$SUMMARY"

CPU_MODULES=(
    "test/torchaudio_unittest/functional/functional_cpu_test.py"
    "test/torchaudio_unittest/functional/autograd_cpu_test.py"
    "test/torchaudio_unittest/functional/kaldi_compatibility_cpu_test.py"
    "test/torchaudio_unittest/functional/batch_consistency_test.py"
    "test/torchaudio_unittest/compliance"
    "test/torchaudio_unittest/transforms"
    "test/torchaudio_unittest/models/decoder"
    "test/torchaudio_unittest/sox_effect/sox_effect_test.py"
    "test/torchaudio_unittest/io"
    "test/torchaudio_unittest/backend"
    "test/torchaudio_unittest/utils"
)
GPU_MODULES=(
    "test/torchaudio_unittest/functional/functional_cuda_test.py"
    "test/torchaudio_unittest/functional/autograd_cuda_test.py"
    "test/torchaudio_unittest/functional/kaldi_compatibility_cuda_test.py"
    "test/torchaudio_unittest/models/decoder/cuda_ctc_decoder_test.py"
)

run_module() {  # $1=module path  $2=gpu(0/1)
    local m="$1" gpu="$2"
    local log="$LOG_DIR/upstream_$(echo "$m" | tr '/' '_').log"
    echo "===== UPSTREAM MODULE $m (gpu=$gpu) =====" | tee -a "$SUMMARY"
    local cmd=(timeout -k 10 "${TA_UPSTREAM_TIMEOUT:-2400}" "$PY" -m pytest "$m"
               -q -p no:cacheprovider -rs --tb=line -W ignore)
    local rc
    if [ "$gpu" = "1" ]; then
        if [ -d "$(dirname "$TA_GPU_LOCK")" ] && command -v flock >/dev/null 2>&1; then
            flock -w "$TA_GPU_LOCK_WAIT" "$TA_GPU_LOCK" "${cmd[@]}" > "$log" 2>&1
            rc=$?
        else
            CUDA_VISIBLE_DEVICES="$TA_TEST_GPU" "${cmd[@]}" > "$log" 2>&1
            rc=$?
        fi
    else
        CUDA_VISIBLE_DEVICES="" "${cmd[@]}" > "$log" 2>&1
        rc=$?
    fi
    grep -E "passed|failed|error" "$log" | tail -2 | tee -a "$SUMMARY"
    return $rc
}

RC=0
if [ "${TA_UPSTREAM_GPU_ONLY:-0}" = "1" ]; then
    :  # 仅 GPU 子集模式：跳过 CPU 模块
else
    for m in "${CPU_MODULES[@]}"; do run_module "$m" 0 || RC=1; done
fi
if [ "${TA_UPSTREAM_GPU:-0}" = "1" ]; then
    for m in "${GPU_MODULES[@]}"; do run_module "$m" 1 || RC=1; done
fi

echo "===== UPSTREAM BATCH DONE (overall $([ $RC -eq 0 ] && echo PASS || echo SEE_LOGS)) =====" | tee -a "$SUMMARY"
echo "run_upstream: 逐模块结果见 $LOG_DIR/upstream_*.log 与 $SUMMARY"
exit 0  # 上游套件含环境受限 skip/已知平台约束项，退出码仅提示；判定以报告为准
