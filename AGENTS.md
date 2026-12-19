# AGENTS.md — pytorch-mars（`2.4` 版本线存档）

> 本文件为 `2.4` 版本线的最小存档入口：旧 README 已按七节规范重写为 README.md，
> 构建/验证细节见 main 分支 AGENTS.md 与本地迁移技能，本文件不赘列。

## 1. 仓库概述

- **项目**：PyTorch（深度学习训练与推理框架），内部版本线 `2.4`（见仓库根 `version.txt`）。
- **Mars 版本**：`torch2.4.0-hpcc3.10.2.6`。
- **目标栈**：Mars HTHPCC（hpcc）——htcc 编译器 + cu-bridge CUDA 兼容层 + hc_runtime/hcdnn/hccl；GPU 一律泛称 "Mars GPU"。
- **分支**：本分支为 `2.4` 版本分支（早期存档线）；`main` 为当前基线线。

## 2. 说明

- 完整构建环境、依赖、实机注意事项与验证数据：见 main 分支 AGENTS.md 与本地迁移技能
  （`mars-hpcc-torch` / `mars-hpcc-offline-build` / `mars-hpcc-github` 等；技能不随仓推送）。
- 旧 README 的镜像/安装/构建说明保留在 git 历史中；其中含规范禁串内容，不得回填至新 README。