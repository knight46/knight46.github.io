---
title: NVLink SHARP 与 NCCL NVLS：把节点内 AllReduce 的规约搬进 NVSwitch
date: 2026-12-11
category: HPC
summary: 从 CUDA multicast object、PTX multimem 指令、NVSwitch SHARP 与 NCCL NVLS transport 的联合数据路径出发，解释 NVLS 如何减少节点内 AllReduce 的重复搬运，并给出性能模型、验证流程与故障检查表。
tags: HPC, GPU Communication, NCCL, NVLink, NVSwitch, AllReduce, Distributed Training
---

# NVLink SHARP 与 NCCL NVLS：把节点内 AllReduce 的规约搬进 NVSwitch

在 8-GPU NVLink 服务器上，`nvidia-smi topo -m` 显示 GPU 互联正常，并不等于 NCCL 的 AllReduce 已经使用 NVLink SHARP。传统 Ring、Tree 与 NVLS 都可能经过 NVLink，但它们对 chunk 的组织方式、GPU SM 承担的工作和 NVSwitch 是否参与规约并不相同。

NVLS（NVLink SHARP）的关键也不是换一套 ring 顺序。它是一条跨越四层的联合数据路径：

```text
NCCL collective/algorithm selection
        ↓
NVLS transport 与 channel 资源
        ↓
CUDA multicast object + PTX multimem 语义
        ↓
NVLink fabric / NVSwitch SHARP reduction
```

只有硬件、驱动、CUDA、NCCL、拓扑和内存映射条件同时满足，NCCL 才可能选择这条路径。本文把 NVLS 限定为 NVLink multicast domain 内的能力；InfiniBand SHARP 是网络侧的另一套 in-network reduction 机制，不能因为都叫 SHARP 就混为一谈。

![Ring 与 NVLS 的概念数据流对比](./pic/ring-vs-nvls-dataflow.svg)

*图 1：8-GPU Ring 与 NVLS 概念数据流。本站依据 NVIDIA Hopper 架构说明、CUDA/PTX 文档和 NCCL NVLS 实现原创绘制，不是逐周期硬件图。未复用第三方图件；许可：本站原创图，可随本文引用并保留来源说明。机制来源：[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)、[PTX `multimem` 指令](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-multimem-ld-reduce) 与 [NCCL NVLS 源码快照](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/nvls.cc)。*

## 1. 背景：Ring 为什么仍会重复搬运

设每个 rank 的 AllReduce 输入为 \(S\) 字节，参与 GPU 数为 \(p\)。经典 Ring AllReduce 通常分为 reduce-scatter 和 all-gather，每一阶段有 \(p-1\) 步。忽略协议头、对齐和尾块后，每个 rank 发送的数据量近似为

\[
V_{\text{ring,send}}\approx 2\frac{p-1}{p}S.
\]

Ring 的优点是链路利用规则、可扩展性好；代价是 chunk 必须逐跳传递，GPU 通信 kernel 还要执行 load、reduce、store 和同步。即使底层每一跳都走 NVLink，数据仍按软件 collective 的阶段流经多个 GPU。

因此需要区分四件事：

- **硬件峰值带宽**：HBM、单条 NVLink 与 NVSwitch fabric 的物理能力；
- **算法带宽（algbw）**：用户 payload 除以 collective 时间；
- **总线带宽（busbw）**：`nccl-tests` 按 collective 通信因子归一化的指标；对 AllReduce，常见换算为 `algbw × 2(p−1)/p`；
- **端到端收益**：训练 step 中 collective 是否位于关键路径，以及被释放的 SM/互连时间能否转化为计算重叠。

NVLS 不会提高 HBM、NVLink 或 Tensor Core 的物理峰值。它改变的是 collective 数据如何进入规约与分发路径，从而减少部分逐跳搬运和 GPU 侧 copy/reduce 工作。

## 2. 硬件层：NVLink、NVSwitch 与 SHARP 的职责边界

NVLink 提供 GPU 间高速链路，NVSwitch 把多条 NVLink 组织成交换 fabric。NVIDIA 的 Hopper 架构资料明确写明：第三代 NVSwitch 支持 multicast 和 NVIDIA SHARP in-network reductions。

这里的 “in-network” 指规约能力进入 NVLink 交换 fabric，而不是所有工作都从 GPU 消失：

1. GPU 仍要发起访问、切分 chunk、执行 collective kernel 并完成同步；
2. CUDA 仍要建立 multicast 地址对象与后备物理内存的关系；
3. NVSwitch reduction engine 对受支持的数据类型与操作执行 fabric 内规约；
4. 结果还要写回或分发到各 rank 可见的内存位置。

所以“NVLS 等于零 SM 占用”是不准确的。更稳妥的说法是：NVLS 可减少 SM 承担的逐跳 copy/reduce 工作，并把一部分规约放到 NVSwitch fabric 中完成。

## 3. 地址层：multicast object 让一个 VA 对应多个物理位置

普通 global pointer 通常指向一个确定的物理 allocation。multicast pointer 则表达“同一虚拟地址偏移对应一组设备上的内存位置”。CUDA Driver API 提供的核心流程是：

1. `cuMulticastCreate` 创建 multicast object，并指定设备数、大小与句柄类型；
2. `cuMulticastAddDevice` 把目标设备加入 multicast team；
3. 查询 multicast granularity，按要求处理大小和对齐；
4. `cuMulticastBindMem` 把各 GPU 的物理 allocation 绑定到 multicast object；
5. 使用通用 VMM 的 `cuMemMap` 把 multicast handle 映射进预留 VA，再设置访问权限；
6. collective 结束或 communicator 销毁时，按生命周期解除映射、解绑并释放资源。

需要特别纠正一个容易出现的误写：公开 Driver API 使用的是通用 `cuMemMap` 完成映射，并不存在一个通用的 `cuMulticastMap` 替代它。

这些 setup 有真实成本：跨 rank 协调 handle、设备集合一致性、对齐、映射和注册都需要时间与元数据。短消息或一次性 communicator 很难摊薄成本。用户 buffer 是否能进入更直接的注册路径，也会受 NCCL 版本、分配方式、CUDA Graph 和内存注册条件影响；不满足时可能使用内部 staging buffer 或退回其他算法。

## 4. 指令层：`multimem.ld_reduce` 与 `multimem.red`

PTX 为 multicast 地址定义了 `multimem.*` 语义。两个核心操作可以概括为：

- `multimem.ld_reduce`：从 multicast 地址对应的多个内存位置取值并执行规约，把结果返回给发起线程；
- `multimem.red`：对 multicast 地址执行 reduction store，使更新作用于 multicast 映射所代表的位置集合。

这不是把普通 `ld.global` 或 `atom.global` 换个拼写。操作数必须是合法的 multimem 地址，支持的操作、数据类型、memory ordering、scope、PTX ISA 版本和目标架构都有约束，应以所用 CUDA Toolkit 的 PTX 文档为准。

从工程角度看，multicast VA 是“对象和地址关系”，`multimem` 是“对这个地址执行什么语义”，NVSwitch SHARP 是“fabric 如何加速该语义”。缺少任意一层，都不能仅凭 GPU 型号推断 NVLS 已经生效。

## 5. NCCL 层：从能力检查到算法选择

NCCL 的 `src/transport/nvls.cc` 展示了 NVLS transport 的版本相关实现。以本文引用的源码快照为例，代码会检查 CUDA multicast API、设备 multicast capability、GPU 数与拓扑条件，并为 communicator 建立 NVLS channel、multicast handle、映射和内存资源。源码还明确将实现标为 “NVLink SHARP (NVLS) transport”。

NCCL 用户文档把 `NVLS` 与 `NVLSTree` 列为 `NCCL_ALGO` 可选算法。两者不能简单等同：

- **NVLS**：核心是 NVLink multicast domain 内的规约与分发路径；
- **NVLSTree**：把节点内/域内 NVLS 能力与层次化 tree/网络路径组合，适合更复杂的 communicator；
- **跨节点 collective**：即使局部阶段使用 NVLS，节点间数据仍需经过 NIC 和网络协议，不能声称整个跨节点 AllReduce 都在 NVSwitch 内完成。

![NVLS 的软件—硬件栈与回退路径](./pic/nvls-software-hardware-stack.svg)

*图 2：NCCL NVLS 从算法选择、transport、multicast VA/PTX 到 NVSwitch SHARP 的分层关系。本站依据 CUDA Driver API、PTX ISA 与 NCCL NVLS 源码原创绘制，未复用第三方图件；许可：本站原创图，可随本文引用并保留来源说明。接口来源：[CUDA Driver API multicast/VMM](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html)、[NCCL 环境变量文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-algo) 与 [NCCL NVLS 源码快照](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/nvls.cc)。*

默认自动选择仍然重要。算法选择还受 NCCL 调优模型、消息大小、channel 数、rank 布局、NVLink domain、driver/CUDA/NCCL 版本和 buffer 条件影响。硬件支持只说明“有资格”，不说明“对当前消息最划算”。

## 6. 一个可检验的数据流、性能与资源模型

可以把一次 NVLS collective 的时间粗略写成

\[
T_{\text{NVLS}}\approx T_{\text{setup,amortized}}
+T_{\text{launch/sync}}
+\max\left(\frac{S}{B_{\text{fabric}}},\frac{N_{\text{op}}}{R_{\text{reduce}}}\right)
+T_{\text{residual-SM}}
+T_{\text{cross-domain}}.
\]

其中：

- \(T_{\text{setup,amortized}}\)：multicast object、映射、注册和 communicator setup 的摊销；
- \(B_{\text{fabric}}\)：目标拓扑上可用的 NVLink/NVSwitch 有效带宽；
- \(R_{\text{reduce}}\)：fabric reduction 对具体 dtype/op 的有效速率；
- \(T_{\text{residual-SM}}\)：chunk 编排、发起访问、同步和收尾等仍由 GPU 承担的工作；
- \(T_{\text{cross-domain}}\)：跨 NVLink domain 或跨节点时拼接其他 transport 的成本。

潜在收益来自三处：

1. 避免 Ring 中同一 chunk 的多次逐跳转发；
2. 减少 GPU SM 执行 copy/reduce 的指令和内存流量；
3. 缩短 collective kernel 占用窗口，为计算/通信重叠留出空间。

潜在反例同样明确：

- 小消息由 launch、同步和 setup 主导；
- communicator 生命周期短，映射成本无法摊销；
- buffer 未进入期望的注册路径，发生 staging；
- communicator 跨越多个 NVLink domain，瓶颈转移到域间或网络；
- collective 原本不在训练关键路径，microbenchmark 变快但 step time 不变；
- 自动调优判断 Ring/Tree 在该消息规模上更合适。

因此不应给 NVLS 写一个脱离机器、版本和消息分布的固定加速比。

## 7. 工程验证流程：证明作业真的走了 NVLS

### 7.1 固定实验边界

先记录 GPU 型号、driver、CUDA、NCCL 版本、容器镜像、rank 到 GPU 的映射，以及 `nvidia-smi topo -m`/fabric 状态。单节点实验要固定 8 张 GPU 的进程布局；多节点实验还要固定 NIC、NUMA 和进程绑核。

### 7.2 保存 NCCL 初始化与调优日志

在隔离测试中使用：

```bash
NCCL_DEBUG=INFO \
NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING \
./build/all_reduce_perf -b 8K -e 8G -f 2 -g 1
```

日志字段会随 NCCL 版本变化，应保存完整原始日志并搜索 NVLS capability、topology、graph、channel 和 algorithm 相关信息。单看一行 “NVLS supported” 仍不足以证明每个消息都选择了 NVLS。

### 7.3 做受控算法对照

分别运行自动选择、`NCCL_ALGO=Ring`、`NCCL_ALGO=NVLS`，跨节点场景再加入 `NCCL_ALGO=NVLSTree`。强制算法只用于诊断与基准，不应长期固化到生产脚本；NCCL 文档也提醒调试类环境变量可能导致次优性能、崩溃或挂起。

每组至少报告：

- 消息大小、warmup 与迭代次数；
- `algbw`、`busbw` 与 out-of-bounds/error check；
- 中位数和尾延迟，而不只取最好一次；
- 强制算法失败、回退或不支持时的完整日志。

### 7.4 回到真实 workload

最后在训练或科学计算任务中比较 step time、collective duration、SM Active、NVLink 吞吐与计算重叠。若 `nccl-tests` 更快但 step time 无变化，说明 collective 可能不在关键路径，或瓶颈已经迁移到计算、网络或输入流水线。

## 8. 局限与常见误区

1. **NVLink 可见不等于 NVLS 已启用。** Ring 同样可以跑在 NVLink 上。
2. **硬件支持不等于当前 communicator 支持。** MIG、容器权限、fabric 状态、异构 GPU、rank 布局和多 rank 共用设备都会改变能力判断。
3. **NVLS 不是零拷贝、零 SM、零同步。** 它减少部分工作，但保留发起、调度和收尾成本。
4. **NVLSTree 不是“跨节点全程 NVSwitch”。** 网络段仍有独立的带宽、时延与协议开销。
5. **强制成功不等于更快。** 自动选择可能有合理的消息阈值；强制失败与强制变慢也要区分。
6. **源码细节会变化。** channel 数、chunk 大小、注册路径和日志文本不能跨 NCCL 版本照搬。
7. **`busbw` 不是硬件计数器。** 它是由 collective 算法因子换算的可比指标，应与实际 NVLink counters 和时间线一起解释。

## 9. 实践检查表

- [ ] 记录 GPU、driver、CUDA、NCCL 与容器版本；
- [ ] 确认目标 GPU 位于同一预期 NVLink multicast domain；
- [ ] 检查 NVSwitch/fabric 健康状态和 rank 到 GPU/NUMA 的绑定；
- [ ] 保存自动选择下的 `INIT,GRAPH,TUNING` 日志；
- [ ] 确认日志中的 capability 与实际 algorithm 选择，不只看硬件型号；
- [ ] 用 `nccl-tests` 固定 GPU 集合、消息范围、迭代数和进程布局；
- [ ] 对比 Auto、Ring、NVLS；跨节点时再测 NVLSTree；
- [ ] 同时报告 algbw、busbw、正确性、P50/P95 与原始日志；
- [ ] 分离 communicator setup 与 steady-state collective 时间；
- [ ] 检查用户 buffer 注册、内部 staging 与 CUDA Graph 条件；
- [ ] 用真实 workload 验证 step time、collective 时间和 SM/链路重叠；
- [ ] 若强制 NVLS 失败或变慢，先恢复自动选择，再区分“不支持”与“不划算”；
- [ ] 升级 driver、CUDA 或 NCCL 后重新验证，不沿用旧阈值。

## 小结

NVLS 是硬件、地址空间、ISA 与 collective runtime 的联合优化。CUDA multicast object 建立“一段 VA 对应多个 GPU 物理位置”的关系，PTX `multimem` 指令表达对这些位置的规约语义，NVSwitch SHARP 在 fabric 中加速规约，NCCL 再负责 capability check、资源建立、channel 编排和算法选择。

它的价值不是创造新的物理带宽，而是减少 Ring 式逐跳数据搬运和部分 SM copy/reduce 工作。可靠的使用顺序是：先确认拓扑与自动选择，再用受控算法对照证明路径，最后回到真实 workload 验证端到端收益。

## 参考资料

- NVIDIA. NVIDIA Hopper Architecture In-Depth. <https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/>
- NVIDIA. NCCL User Guide 2.32.3 — `NCCL_ALGO`. <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-algo>
- NVIDIA. CUDA Driver API — Virtual Memory Management and Multicast APIs. <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html>
- NVIDIA. PTX ISA — `multimem.ld_reduce`. <https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-multimem-ld-reduce>
- NVIDIA. PTX ISA — `multimem.red`. <https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-multimem-red>
- NVIDIA/NCCL. NVLS transport implementation, commit `351f33fd087e0c4d0cfb99f1c61dc13da7996c28`, Apache-2.0. <https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/nvls.cc>
- NVIDIA. nccl-tests, BSD-3-Clause. <https://github.com/NVIDIA/nccl-tests>
