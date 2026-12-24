# Demo 案例总述（mars/samples/）

本目录收录 pytorch-mars 的可运行 Demo 案例，一个案例一个文件夹，每案例自带
README（运行说明：怎么跑、预期输出）。案例均需在 Mars HTHPCC 真机环境
（HPCC_PATH 就绪、cu-bridge 编译链可用）下运行。

| 案例 | 说明 | 运行方式 |
|---|---|---|
| [libtorch_demo/](libtorch_demo/) | libtorch C++ API 最小示例：cmake_hpcc/make_hpcc 编译并运行，验证链接与设备执行 | `bash libtorch_demo/run_libtorch_demo.sh` |
| [cpp_extension_cuda_demo/](cpp_extension_cuda_demo/) | CUDA extension 两套路径：setuptools 打包（mypackage）与 JIT compile，含 device 信息查询与 cuDNN extension | `bash cpp_extension_cuda_demo/run_cpp_extension_cuda_demo.sh` |

> 构建安装 wheel 后，`share/sample/` 下也会安装同名案例（CMake install 规则）。
> 运行环境与详细步骤见 [../QUICK_START.md](../QUICK_START.md) 与 [../ENV.md](../ENV.md)。
