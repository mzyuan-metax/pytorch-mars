#!/bin/bash
set -x

export HPCC_PATH=${HPCC_PATH:-"/opt/hpcc/"}
export CUCC_PATH=${HPCC_PATH}/tools/cu-bridge/
export PATH=${CUCC_PATH}/tools/:${PATH}

cd $(dirname $0)

rm -rf build && mkdir build && cd build

cmake_hpcc -DCMAKE_PREFIX_PATH=`python -c 'import torch;print(torch.utils.cmake_prefix_path)'` ..
make_hpcc

./libtorch_demo

ret=$?

if [[ ${ret} != 0 ]]; then
  echo "Libtorch_demo failed"
else
  echo "Libtorch_demo passed"
fi

