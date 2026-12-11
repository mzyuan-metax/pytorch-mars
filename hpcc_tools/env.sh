#!/bin/bash
export HPCC_PATH=${HPCC_PATH:-/opt/hpcc/}
export PATH=${HPCC_PATH}/tools/cu-bridge/tools:${PATH}
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/ompi/lib:${LD_LIBRARY_PATH}
export CMAKE_PREFIX_PATH=${CONDA_PREFIX:-"$(dirname $(which conda))/../"}
