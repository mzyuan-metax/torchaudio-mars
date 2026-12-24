#!/usr/bin/env bash
# mars/scripts/install_deps.sh — 离线感知依赖安装
#
# 用法：
#   bash mars/scripts/install_deps.sh [wheelhouse-dir]
#
# 行为：
#   - 默认 wheelhouse：$VIRTUAL_ENV 探测失败时用 /home/test/mars-build/pip_deps；
#   - 离线优先：pip install --no-index --find-links <wheelhouse>；
#   - 仅装运行/测试所需轻量依赖（torch 为前置，不在本脚本范围）；
#   - sox 真实库 / SDK ffmpeg / xcb 库为环境路径依赖（非 pip），见 mars/ENV.md，
#     由 mars/tests/env_mars.sh 在运行期自动探测，本脚本不处理。
set -euo pipefail

WHEELHOUSE="${1:-/home/test/mars-build/pip_deps}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "${VIRTUAL_ENV:-}" ]; then
    echo "install_deps: 未激活 venv（VIRTUAL_ENV 未设置）——先 source 目标 venv" >&2
    exit 1
fi
if [ ! -d "$WHEELHOUSE" ]; then
    echo "install_deps: wheelhouse 不存在: $WHEELHOUSE" >&2
    exit 1
fi

# 运行依赖（torchaudio 本体的依赖由 wheel metadata 携带；此处装测试/工具链轻量件）
PKGS=(packaging wheel setuptools pytest expecttest parameterized scipy Pillow)

echo "install_deps: venv=$VIRTUAL_ENV wheelhouse=$WHEELHOUSE"
"$VIRTUAL_ENV/bin/pip" install --no-index --find-links "$WHEELHOUSE" "${PKGS[@]}"

# 环境路径依赖提示（非 pip）
cat <<'EOF'
install_deps: 提示——以下运行依赖为环境路径口径（非 pip），见 mars/ENV.md：
  - 真实 libsox.so（sox 源码构建产物 → LD_LIBRARY_PATH）
  - SDK ffmpeg 库 + xcb 库（torio ffmpeg 扩展）
  - libhtomp.so（$HPCC_PATH/htgpu_llvm/lib）
  运行测试前：source mars/tests/env_mars.sh
EOF
