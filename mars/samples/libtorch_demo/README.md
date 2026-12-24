# libtorch_demo — libtorch C++ API 最小示例

验证通过 cu-bridge 编译链（`cmake_hpcc` / `make_hpcc`）构建并运行 libtorch
C++ 程序：设备探测、张量创建与 GPU 执行。

## 前置条件

- 已安装 pytorch-mars wheel（`import torch` 可用，`torch.cuda.is_available()` 为 True）
- Mars HTHPCC 软件栈就绪：`HPCC_PATH` 已设置，cu-bridge 在
  `$HPCC_PATH/tools/cu-bridge/`（`cmake_hpcc` / `make_hpcc` 在 PATH）
- GPU 设备节点可用（`/dev/htcd`，用户在 video 组）

## 运行

```bash
bash run_libtorch_demo.sh
```

脚本流程：清理并创建 `build/` → `cmake_hpcc` 配置（CMAKE_PREFIX_PATH 取
`torch.utils.cmake_prefix_path`）→ `make_hpcc` 编译 → 运行 `libtorch_demo`。

## 预期输出

编译无错误；运行输出设备信息与张量运算结果，最后打印：

```
Libtorch_demo passed
```

失败时打印 `Libtorch_demo failed` 并以非零码退出。

> 环境口径与排错见 [../../QUICK_START.md](../../QUICK_START.md) 与 [../../ENV.md](../../ENV.md)。
