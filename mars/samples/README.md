# Demo 案例总述（mars/samples/）

本目录收录 pytorch-mars 2.0 分支的可运行 Demo 案例（原 `hpcc_samples/`
移入），一个案例一个文件夹。案例均需在 Mars HTHPCC 真机环境（HPCC_PATH
就绪、cu-bridge 编译链可用）下运行。

## 基础 API 案例

| 案例 | 说明 | 运行方式 |
|---|---|---|
| [libtorch_demo/](libtorch_demo/) | libtorch C++ API 最小示例：cmake_hpcc/make_hpcc 编译并运行，验证链接与设备执行 | `bash libtorch_demo/run_libtorch_demo.sh` |
| [cpp_extension_cuda_demo/](cpp_extension_cuda_demo/) | CUDA extension 两套路径：setuptools 打包（mypackage）与 JIT compile，含 device 信息查询与 cuDNN extension | `bash cpp_extension_cuda_demo/run_cpp_extension_cuda_demo.sh` |

## 训练 / 推理案例

| 案例 | 说明 |
|---|---|
| [bert/](bert/) | BERT 训练/微调案例（configs 含日常回归口径 configs_daily） |
| [bert_ddp/](bert_ddp/) | BERT DDP 双卡分布式训练 |
| [bert_large_finetune/](bert_large_finetune/) | BERT large 收敛性微调（含 AMP 变体） |
| [amp/](amp/) | BERT 混合精度（AMP）训练示例 |
| [LanguageModeling/BERT/](LanguageModeling/BERT/) | 上游 BERT 参考实现移植（模型/调度器/蒸馏/ triton 子目录；spd_*.sh 为性能脚本口径） |
| [dlrm/](dlrm/) | DLRM 推荐模型（数据生成 + 模块 + 配置，配合 hpcc_tests/dlrm 算子测试） |
| [resnet50/](resnet50/) | ResNet50 训练案例（configs + 运行入口） |
| [resnet50_amp/](resnet50_amp/) | ResNet50 混合精度训练 |
| [resnet50_ddp/](resnet50_ddp/) | ResNet50 DDP 双卡分布式训练 |
| [resnet50_imagenet/](resnet50_imagenet/) | ResNet50 ImageNet 规模训练入口 |
| [resnet50_ngc/](resnet50_ngc/) | ResNet50 NGC 风格案例（含 Dockerfile 与脚本集） |
| [yolov5/](yolov5/) | YOLOv5 检测模型案例 |

> 批量运行入口见 `hpcc_tests/run_samples.sh`（路径已同步指向 mars/samples/）。
> 构建安装 wheel 后，`share/sample/` 下也会安装 libtorch_demo /
> cpp_extension_cuda_demo（CMake install 规则）。运行环境与详细步骤见
> [../QUICK_START.md](../QUICK_START.md) 与 [../ENV.md](../ENV.md)。