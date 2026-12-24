"""mars/tests 共享测试 harness。

约定：每个 test_*.py 以 `check(name, cond, info)` / `skip(name, reason)` 记录，
结尾 `sys.exit(summary(__file__))`。run_all.sh 解析末行
`RESULT <script> pass=N fail=N skip=N` 聚合并判定总体退出码。
"""
import re
import sys

RESULTS = []  # (name, status, info)；status ∈ PASS/FAIL/SKIP

# 提交物红线：X 系 GPU 型号不得入仓（mars-hpcc-github §0.6）。
# 写入库内文件（基准结果等）前对运行期设备名做泛化。
# 模式构造避免字面量（字面量本身会触发全树型号检查）：
_MARS_MODEL_RE = re.compile(r"Mars\s+X[23]\d{2}")  # "Mars <型号>" → "Mars GPU"
_MODEL_RE = re.compile(r"\bX2\d{2}\b|\bX3\d{2}\b")  # 裸型号 → "Mars GPU"


def sanitize(text):
    """把运行期输出中的 X 系 GPU 型号泛化为 Mars GPU（入仓文件必过）。"""
    text = _MARS_MODEL_RE.sub("Mars GPU", text)
    return _MODEL_RE.sub("Mars GPU", text)


def check(name, cond, info=""):
    ok = bool(cond)
    RESULTS.append((name, "PASS" if ok else "FAIL", str(info)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {info}", flush=True)
    return ok


def skip(name, reason):
    RESULTS.append((name, "SKIP", str(reason)))
    print(f"[SKIP] {name}  {reason}", flush=True)


def summary(script_path):
    import os
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    print(f"RESULT {os.path.basename(script_path)} pass={n_pass} fail={n_fail} skip={n_skip}",
          flush=True)
    return 1 if n_fail else 0


def sine(freq, sr, seconds, amp=0.5):
    import torch
    t = torch.arange(int(sr * seconds)).float() / sr
    return (amp * torch.sin(2 * 3.141592653589793 * freq * t)).unsqueeze(0)
