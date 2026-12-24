# mars/tests/env_mars.sh — torchaudio-mars 真机测试共享运行环境
#
# 被 run_all.sh / run_upstream.sh source（勿直接执行）。职责：
#   1. HPCC_PATH 自动 export（默认 /opt/hpcc，须先于 import torch）；
#   2. venv 探测：$VIRTUAL_ENV > $TA_VENV > 已知真机路径；
#   3. LD_LIBRARY_PATH 全链：SDK ffmpeg（torio 后端）+ hgpu_llvm（libhtomp.so
#      运行解析）+ hpcc lib/ompi + torch/lib + 真实 libsox.so + xcb 库
#      （SDK ffmpeg 链经 libavdevice 依赖 libxcb-shm.so.0，缺失则 _torio_ffmpeg
#      初始化失败——已知平台运行时坑，见 mars/docs/KNOWN-ISSUES.md）；
#   4. GPU 设备与锁：TA_TEST_GPU（默认 1；GPU0 为外部服务勿动）、
#      TA_GPU_LOCK（flock 文件，目录不存在则跳过锁）。
#
# 可覆盖变量：HPCC_PATH / TA_VENV / TA_TEST_GPU / TA_GPU_LOCK / TA_GPU_LOCK_WAIT

# ---- HPCC_PATH 自动 export ----
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
if [ ! -d "$HPCC_PATH" ]; then
    echo "env_mars: HPCC_PATH 不存在: $HPCC_PATH" >&2
    return 1 2>/dev/null || exit 1
fi

# ---- venv 探测（须含已安装的 torchaudio）----
if [ -z "${VIRTUAL_ENV:-}" ]; then
    for _v in "${TA_VENV:-}" /home/test/fa-venv; do
        if [ -n "$_v" ] && [ -x "$_v/bin/python" ]; then
            export VIRTUAL_ENV="$_v"
            break
        fi
    done
fi
if [ -z "${VIRTUAL_ENV:-}" ] || [ ! -x "$VIRTUAL_ENV/bin/python" ]; then
    echo "env_mars: 未找到 venv（设 TA_VENV 或 VIRTUAL_ENV）" >&2
    return 1 2>/dev/null || exit 1
fi
export PATH="$VIRTUAL_ENV/bin:$HPCC_PATH/ffmpeg/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH"

# ---- LD_LIBRARY_PATH 全链 ----
export LD_LIBRARY_PATH="$HPCC_PATH/ffmpeg/lib:$HPCC_PATH/ffmpeg/thirdparty/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 真实 libsox.so 探测（sox stub 陷阱：仓库 third_party/sox 的 libsox.so 是仅链接
# stub，运行需环境真实库）。候选：sox 源码构建目录 / 系统路径 / torchaudio 包内
# lib 目录（若真实库已置入）。
for _d in /home/test/fa-offline/sox-14.4.2/src/.libs /usr/local/lib /usr/lib/x86_64-linux-gnu; do
    if [ -f "$_d/libsox.so" ]; then
        export LD_LIBRARY_PATH="$_d:$LD_LIBRARY_PATH"
        break
    fi
done
_TA_PKG_LIB="$("$VIRTUAL_ENV/bin/python" -c "import os, torchaudio; print(os.path.join(os.path.dirname(torchaudio.__file__), 'lib'))" 2>/dev/null)"
if [ -n "$_TA_PKG_LIB" ] && [ -f "$_TA_PKG_LIB/libsox.so" ]; then
    case ":$LD_LIBRARY_PATH:" in
        *":$_TA_PKG_LIB:"*) ;;
        *) export LD_LIBRARY_PATH="$_TA_PKG_LIB:$LD_LIBRARY_PATH" ;;
    esac
fi
unset _TA_PKG_LIB _d

# xcb 库（SDK ffmpeg 链依赖 libxcb-shm.so.0 等；候选为项目固化的离线目录）
for _d in /home/test/fa-offline/xcb-libs; do
    if [ -f "$_d/libxcb-shm.so.0" ]; then
        export LD_LIBRARY_PATH="$_d:$LD_LIBRARY_PATH"
        break
    fi
done
unset _d

# sox CLI 探测（上游 sox_effect 测试以 sox 命令行作 oracle 对拍；环境构建产物
# 目录若在 PATH 外则补入——仅补目录，不安装任何东西）
for _d in /home/test/fa-offline/sox-14.4.2/src; do
    if [ -x "$_d/sox" ]; then
        case ":$PATH:" in
            *":$_d:"*) ;;
            *) export PATH="$_d:$PATH" ;;
        esac
        break
    fi
done
unset _d

# ---- GPU 设备与锁 ----
export TA_TEST_GPU="${TA_TEST_GPU:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$TA_TEST_GPU}"
export TA_GPU_LOCK="${TA_GPU_LOCK:-/home/test/.gpu-test.lock}"
export TA_GPU_LOCK_WAIT="${TA_GPU_LOCK_WAIT:-7200}"
export TA_TEST_TIMEOUT="${TA_TEST_TIMEOUT:-900}"

# 推送卫生：不写 __pycache__
export PYTHONDONTWRITEBYTECODE=1
