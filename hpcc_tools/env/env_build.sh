#!/bin/bash

export PATH=${HPCC_PATH}/tools/cu-bridge/tools:${PATH}
export HPCC_CLANG_PATH=${HPCC_PATH}/htgpu_llvm/bin
export LD_LIBRARY_PATH=$HPCC_PATH/lib:${LD_LIBRARY_PATH}
export CMAKE_PREFIX_PATH=${CONDA_PREFIX:-"$(dirname $(which conda))/../"}
