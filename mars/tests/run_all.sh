#!/usr/bin/env bash
# mars/tests/run_all.sh — torchaudio-mars 功能测试一键 runner
#
# 用法：
#   bash mars/tests/run_all.sh              # 全量（CPU + GPU1）
#   TA_BENCH=1 bash mars/tests/run_all.sh   # 追加 CUCTC 吞吐基准（GPU）
#   TA_TEST_GPU=0 bash mars/tests/run_all.sh  # 指定 GPU 卡号（默认 1）
#
# 行为：
#   - env_mars.sh 自动 export HPCC_PATH/venv/LD_LIBRARY_PATH（含真实 libsox 与
#     xcb 库探测）；GPU 模块经 flock 排队（TA_GPU_LOCK，目录不存在则跳过锁）；
#   - 逐模块运行 test_*.py，解析 RESULT 行聚合；任一 FAIL → 退出码 1；
#   - SKIP 为环境受限条件跳过（四态清单中「不计入分母」项），不影响退出码；
#   - 日志与 SUMMARY 落 mars/tests/last_run/（不入库，见 .gitignore）。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

# ---- 相对路径自检（§5A runner 可复现门禁：$HERE/../.. 必须是仓库根）----
if [ ! -f "$ROOT/README.md" ] || [ ! -d "$HERE" ]; then
    echo "run_all: 路径自检失败——$HERE/../.. 不是仓库根（缺 README.md）" >&2
    exit 2
fi

# shellcheck source=/dev/null
source "$HERE/env_mars.sh" || exit 2
PY="$VIRTUAL_ENV/bin/python"

LOG_DIR="${TA_LOG_DIR:-$HERE/last_run}"
mkdir -p "$LOG_DIR"
SUMMARY="$LOG_DIR/SUMMARY.txt"
: > "$SUMMARY"

htsmi_snap() {
    command -v ht-smi >/dev/null 2>&1 && ht-smi 2>/dev/null | tail -12 > "$1" || true
}

run_cpu_module() {  # $1=script
    local log="$LOG_DIR/$(basename "$1" .py).log"
    echo "===== RUN $1 (cpu) =====" | tee -a "$SUMMARY"
    CUDA_VISIBLE_DEVICES="" timeout -k 10 "$TA_TEST_TIMEOUT" "$PY" "$HERE/$1" > "$log" 2>&1
    local rc=$?
    tail -n 1 "$log" | tee -a "$SUMMARY"
    [ $rc -ne 0 ] && [ $rc -ne 1 ] && echo "run_all: $1 异常退出 rc=$rc" | tee -a "$SUMMARY"
    return $rc
}

run_gpu_module() {  # $1=script
    local log="$LOG_DIR/$(basename "$1" .py).log"
    echo "===== RUN $1 (gpu=$TA_TEST_GPU) =====" | tee -a "$SUMMARY"
    local cmd=(timeout -k 10 "$TA_TEST_TIMEOUT" "$PY" "$HERE/$1")
    local rc
    if [ -d "$(dirname "$TA_GPU_LOCK")" ] && command -v flock >/dev/null 2>&1; then
        htsmi_snap "$LOG_DIR/htsmi_before_gpu.txt"
        flock -w "$TA_GPU_LOCK_WAIT" "$TA_GPU_LOCK" "${cmd[@]}" > "$log" 2>&1
        rc=$?
        htsmi_snap "$LOG_DIR/htsmi_after_gpu.txt"
    else
        CUDA_VISIBLE_DEVICES="$TA_TEST_GPU" "${cmd[@]}" > "$log" 2>&1
        rc=$?
    fi
    tail -n 1 "$log" | tee -a "$SUMMARY"
    return $rc
}

TOTAL_RC=0
declare -a RESULT_LINES=()

record() {  # $1=rc $2=script
    RESULT_LINES+=("$2 rc=$1")
    [ "$1" -ne 0 ] && TOTAL_RC=1
}

# ---- 模块执行顺序：探针 → CUCTC(GPU) → IO → sox → CPU 算子 → API 面 ----
for m in test_env_probe.py; do run_cpu_module "$m"; record $? "$m"; done
run_gpu_module test_cuctc.py; record $? "test_cuctc.py"
for m in test_io.py test_sox_effects.py test_ops_cpu.py test_api_surface.py; do
    run_cpu_module "$m"; record $? "$m"
done

if [ "${TA_BENCH:-0}" = "1" ]; then
    run_gpu_module bench_cuctc.py; record $? "bench_cuctc.py"
fi

# ---- 总汇总 ----
{
    echo ""
    echo "========== RUN_ALL SUMMARY =========="
    for line in "${RESULT_LINES[@]}"; do echo "$line"; done
    echo "overall: $([ $TOTAL_RC -eq 0 ] && echo PASS || echo FAIL)"
    echo "gpu=$TA_TEST_GPU lock=$TA_GPU_LOCK log_dir=$LOG_DIR"
} | tee -a "$SUMMARY"

# 把各模块 RESULT 行收进 SUMMARY（便于审计）
for f in "$LOG_DIR"/test_*.log "$LOG_DIR"/bench_cuctc.log; do
    [ -f "$f" ] && grep -H "^RESULT" "$f" >> "$SUMMARY"
done

exit $TOTAL_RC
