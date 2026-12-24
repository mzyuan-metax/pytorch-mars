#!/bin/bash
# install_deps.sh [wheelhouse目录]  — 离线感知构建依赖安装（mars-hpcc-github §6A.6）。
# 默认 wheelhouse：$PIP_DEPS_DIR 或 $HOME/mars-build/pip_deps。
# 在线环境可留空 wheelhouse 走 pip 源（本仓库目标场景为离线真卡机，全离线）。
set -euo pipefail
WHEELHOUSE=${1:-${PIP_DEPS_DIR:-"$HOME/mars-build/pip_deps"}}
PY=${PYTHON:-python3}

echo "== install_deps: wheelhouse=$WHEELHOUSE"
if [ ! -d "$WHEELHOUSE" ]; then
  echo "ERROR: wheelhouse 目录不存在: $WHEELHOUSE" >&2
  echo "离线环境请先物化依赖 wheel（清单见 mars/DEPS.md）；在线环境请显式指定源。" >&2
  exit 1
fi

# 校验和（若 wheelhouse 带 SHA256SUMS 则核验）
if [ -f "$WHEELHOUSE/SHA256SUMS" ]; then
  (cd "$WHEELHOUSE" && sha256sum -c SHA256SUMS --quiet) && echo "sha256: OK"
fi

# 关键构建依赖（精确版本以 mars/DEPS.md 与 wheelhouse 实际内容为准）
$PY -m pip install --no-index --find-links "$WHEELHOUSE" \
  numpy cmake ninja setuptools pyyaml requests \
  mkl-include mkl-static typing-extensions sympy networkx filelock fsspec optree psutil jinja2

$PY -m pip list --format=freeze | head -5
echo "== install_deps done"
