#!/bin/bash


if [[ $1 == "" ]]; then
    echo "please give hpcctime log"
    exit 1
fi
hpcclog=$1

if [[ $2 == "" ]]; then
    echo "please give cudatime log"
    exit 1
fi
cudalog=$2

compare=compare.log
if [[ $3 != "" ]]; then
    compare=$3
fi



if [[ $4 != "" ]]; then
    python GetElemInfo.py --get_compare_time_log  \
                      --hpcc_time_log $hpcclog  \
                      --cuda_time_log $cudalog \
		              --compare_time_log $compare \
                      --filter_no_time
else
    python GetElemInfo.py --get_compare_time_log  \
                        --hpcc_time_log $hpcclog  \
                        --cuda_time_log $cudalog \
                        --compare_time_log $compare
fi
