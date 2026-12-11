#!/bin/bash

function set_cmodel_env() {
    export USE_TDUMP=OFF
    export TMEM_LOG=OFF
    export DEBUG_ITRACE=0
    export ISU_FASTMODEL=1
    export MXLOG_LEVEL=err  # verbose, debug, info, warn, err, critical, off
    export MCCL_P2P_DISABLE=1
}

function unset_cmodel_env() {
    unset USE_TDUMP
    unset TMEM_LOG
    unset DEBUG_ITRACE
    unset ISU_FASTMODEL
    unset MXLOG_LEVEL
    unset MCCL_P2P_DISABLE
}

export PATH=${HPCC_PATH}/tools/cu-bridge/tools:${PATH}
export HPCC_CLANG_PATH=${HPCC_PATH}/htgpu_llvm/bin
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:${LD_LIBRARY_PATH}

unset_cmodel_env
set_cmodel_env