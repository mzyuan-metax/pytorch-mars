#!/bin/bash
# build.sh <ver> [max_jobs] [mode:wrapper|direct] [ninja 0|1]
# pytorch-mars 离线真卡构建包装（含产物门禁）。
# 路径默认值可用环境变量覆盖（BUILD_ROOT / SRC_DIR / VENV_DIR / PIP_DEPS_DIR /
# BUILD_OUT_DIR / BUILD_LOG_DIR），环境口径见 mars/ENV.md 与 mars/QUICK_START.md。
set -uo pipefail
VER=$1; MAX_JOBS=${2:-40}; MODE=${3:-direct}; NINJA=${4:-0}
BUILD_ROOT=${BUILD_ROOT:-"$HOME/mars-build"}
SRC=${SRC_DIR:-"$BUILD_ROOT/torch-$VER"}
VENV=${VENV_DIR:-"$BUILD_ROOT/venv-$VER"}
PIP_DEPS=${PIP_DEPS_DIR:-"$BUILD_ROOT/pip_deps"}
BUILD_OUT=${BUILD_OUT_DIR:-"$BUILD_ROOT/build_out"}
BUILD_LOGS=${BUILD_LOG_DIR:-"$BUILD_ROOT/build_logs"}
HPCC_SDK=${HPCC_PATH:-/opt/hpcc}

export PATH="$VENV/bin:$PATH"
export HPCC_PATH="$HPCC_SDK"
# 版本注入：mars 版本标识 torch2.14.0a0-hpcc3.10.2.6（连字符式）→ PEP 440 本地段；
# wheel 文件名/METADATA 经 PEP 427/440 归一化为点号式 +torch2.14.0a0.hpcc3.10.2.6；
# 口径详见 AGENTS.md §1（仓内唯一载体）
export PYTORCH_HPCC_VERSION=${PYTORCH_HPCC_VERSION:-3.10.2.6}
export HPCC_VERSION=${HPCC_VERSION:-3.10.2.6}
export BUILD_TEST=0
# htcc 在 htgpu_llvm/bin（不在 bin/）；cu-bridge tools 提供 nvcc/cucc 包装
export PATH="$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:${LD_LIBRARY_PATH:-}"
# 宿主 g++ TU 需 SDK 头全子目录（排除 thrust/hctlass：limits.h 遮蔽问题）
SDK_INC="$HPCC_PATH/include"
SDK_SUBS="$(ls -d "$SDK_INC"/*/ 2>/dev/null | grep -v -E '/(thrust|hctlass)/$' | tr '\n' ':' | sed 's/:$//')"
export CPLUS_INCLUDE_PATH="$SDK_INC:$SDK_SUBS${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export C_INCLUDE_PATH="$SDK_INC:$SDK_SUBS${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
# py3.10 user-space headers（torch 2.0 线在系统 py3.10 构建时需要；其余版本不影响）
PYVER=$("$VENV/bin/python" -c 'import sys; print("%d%d" % sys.version_info[:2])' 2>/dev/null || echo 0)
if [ "$PYVER" = "310" ] && [ -d "${PY310_ROOT:-$BUILD_ROOT/py310-root}" ]; then
  export CPLUS_INCLUDE_PATH="${PY310_ROOT:-$BUILD_ROOT/py310-root}:$CPLUS_INCLUDE_PATH"
  export C_INCLUDE_PATH="${PY310_ROOT:-$BUILD_ROOT/py310-root}:$C_INCLUDE_PATH"
fi
export CUCC_CMAKE_ENTRY=2 CUCC_USE_GOPENMP=1 CUCC_TARGETS=htcore1000
export TORCH_CUDA_ARCH_LIST=8.0 BUILD_CAFFE2_OPS=0 BUILD_CAFFE2=0 USE_OPENMP=1
export USE_NNPACK=0 USE_QNNPACK=0 USE_SYSTEM_NCCL=1 USE_MPI=0 USE_GLOO=1 USE_CCACHE=0
# 分布式：传统 ProcessGroupNCCL 路径（hccl）；symm_mem/torchcomms 缺口门控见 KNOWN-ISSUES
export USE_DISTRIBUTED=1
export MAX_JOBS=$MAX_JOBS
export USE_NINJA=$NINJA
export PIP_NO_INDEX=1 PIP_FIND_LINKS="$PIP_DEPS" PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$BUILD_LOGS"
LOG="$BUILD_LOGS/build-old-$VER-$(date +%Y%m%d_%H%M%S).log"
cd "$SRC" || exit 2
rm -rf dist
VERBASE=$(cat version.txt 2>/dev/null | tr -d '[:space:]')
echo "=== build-old $VER base=$VERBASE mode=$MODE jobs=$MAX_JOBS ninja=$NINJA log=$LOG"
if [ "$MODE" = wrapper ]; then
  NINJA_ARG=""
  if [ "$NINJA" = 1 ]; then NINJA_ARG="--enable_ninja"; fi
  bash hpcc_tools/build_and_run.sh --hpcc_path "$HPCC_PATH" --py_setup_cmd bdist_wheel --max_jobs "$MAX_JOBS" --dst_wheel_dir_path "$BUILD_OUT" $NINJA_ARG 2>&1 | tee "$LOG"
  RC=${PIPESTATUS[0]}
else
  python setup.py bdist_wheel 2>&1 | tee "$LOG"
  RC=${PIPESTATUS[0]}
fi
echo "BUILD_RC=$RC LOG=$LOG"
# ---- 产物门禁（防假 PASS）----
CPTAG=$("$VENV/bin/python" -c 'import sys; print("cp%d%d" % sys.version_info[:2])' 2>/dev/null || echo cp312)
# 产物名门禁按 PEP 427/440 归一化点号式：+torch<ver>.hpcc<SDK>（连字符式标识
# torch<ver>-hpcc<SDK> 在 wheel 名中归一化为点号式，见 AGENTS.md §1）
EXPECTED="torch-${VERBASE}+torch${VERBASE}.hpcc${PYTORCH_HPCC_VERSION}-${CPTAG}-${CPTAG}-linux_x86_64.whl"
WHL=$(ls -t dist/torch-*.whl 2>/dev/null | head -1)
if [ -z "$WHL" ]; then echo "GATE: FAIL no wheel"; exit 1; fi
BN=$(basename "$WHL")
if [ "$BN" != "$EXPECTED" ]; then echo "GATE: FAIL name: got=$BN want=$EXPECTED"; exit 1; fi
SIZE=$(stat -c%s "$WHL")
echo "GATE: wheel=$WHL size=$((SIZE/1024/1024))MB"
if [ "$SIZE" -le 104857600 ]; then echo "GATE: FAIL skeleton wheel"; exit 1; fi
# cu-bridge cmake_hpcc 可能吞 make 退出码（BUILD_RC=0 假 PASS）：日志级 Error 检测
if grep -qE "\] Error [0-9]+" "$LOG"; then echo "GATE: FAIL make errors in log"; exit 1; fi
# 关键扩展模块存在性（防假 PASS：wheel 缺 _C.so 则 import torch 必败）
if ! "$VENV/bin/python" - "$WHL" <<'PYEOF'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
sys.exit(0 if any(n.startswith("torch/_C") and n.endswith(".so") for n in z.namelist()) else 1)
PYEOF
then echo "GATE: FAIL missing torch/_C*.so"; exit 1; fi
sha256sum "$WHL"
exit $RC
