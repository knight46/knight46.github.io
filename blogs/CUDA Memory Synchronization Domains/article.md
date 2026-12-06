---
title: CUDA Memory Synchronization Domains：隔离通信流量，缩短 Hopper 上的 Fence 等待
date: 2026-12-07
category: CUDA 高性能计算
summary: 从 fence cumulativity 与 interference 出发，解释 Hopper Memory Synchronization Domains 的语义、逻辑域到物理域的映射、CUDA Runtime 与 NCCL 2.16+ 的用法，并给出性能模型、实验流程和正确性检查表。
tags: CUDA, Hopper, Memory Model, NCCL, HPC
---

# CUDA Memory Synchronization Domains：隔离通信流量，缩短 Hopper 上的 Fence 等待

在分布式训练或多 GPU 科学计算中，“计算 kernel 与通信 kernel 已经进入不同 stream”并不等于两者完全互不干扰。调度时间线可以重叠，HBM 计算流也可能与 NCCL 的 NVLink、PCIe 或网络流量并发，但某个 fence、原子操作或 kernel 边界上的隐式同步仍可能等待一组与当前计算无关的在途写事务。

Hopper（compute capability 9.0）与 CUDA 12.0 引入的 **Memory Synchronization Domains**，优化的正是这组等待关系：为 kernel launch 选择 domain，让写事务与 fence 带上同一个 domain ID；fence 只排序与自己同域的写。把本地计算留在 default domain，把远端通信放入 remote domain，可以缩小计算侧 fence 的保守等待集合。

这个机制不会增加 NVLink 带宽，也不会赋予地址访问权限。它以新的正确性责任换取更少的 fence interference：**同域内 device-scope fence 仍然足够；跨域建立依赖必须使用 system-scope fence。**

## 1. 背景：为什么并发通信会拖慢本地 fence

CUDA 内存模型中的 fence 不只是等待当前线程自己发出的写。当同步链跨过多个线程或 agent 时，还要满足 **cumulativity（累积性）**：如果线程 B 已经看见线程 A 的写，随后 B 通过更宽作用域把状态发布给线程 C，那么 C 也必须能看见同步链所要求的 A 的写。

硬件执行 fence 时并不知道某个在途写究竟是：

- 源码同步关系真正要求可见的写；
- 还是因为执行时序碰巧已经对当前线程可见、但与协议无关的写。

为了守住内存模型，GPU 必须保守地扩大等待集合。典型场景是：

1. 计算 kernel 持续写本地 HBM；
2. 并行 NCCL kernel 通过 NVLink/PCIe 发出远端写；
3. 计算 kernel 结束，或执行显式 fence/带同步语义的原子操作；
4. fence 为满足累积性，可能部分或全部等待更慢的远端写排空。

因此，两个 kernel 即使位于不同 stream、在时间线上也确实重叠，仍可能在尾部同步点互相拖慢。fence 既可以由 <code>__threadfence*</code> 或 atomic 显式产生，也可能为 kernel 边界、stream/event 依赖等 synchronizes-with 关系隐式产生。

![单域与双域下 fence 等待集合的差异](./pic/mem-sync-domain-fence-interference.svg)

*图 1：单域时，计算 fence 的保守等待集合可能同时包含本地 HBM 写和无关的远端写；双域时，default-domain fence 只排序 default-domain 写。跨域 producer/consumer 依赖必须使用 system-scope fence。本站依据 NVIDIA CUDA Programming Guide 的 Memory Fence Interference 与 Isolating Traffic with Domains 语义原创绘制，未复用 NVIDIA 或第三方图形资产。许可：本站原创图，可在保留本文链接和来源说明的前提下引用。机制来源：[CUDA Programming Guide — Memory Synchronization Domains](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/memory-sync-domains.html)。*

## 2. 机制：domain 缩小 fence 的“撒网范围”

从 CUDA 12.0 开始，在支持该能力的设备上，每次 kernel launch 都关联一个 domain ID。核心规则可以压缩成三条：

1. **写事务带有 launch 对应的 domain ID；**
2. **fence 只排序与自己 domain ID 匹配的写；**
3. **不同 domain 之间的顺序必须由 system-scope fencing 建立。**

设计算 kernel 位于物理域 \(D_0\)，通信 kernel 位于物理域 \(D_1\)。计算侧 fence 的等待集合可概念化为

\[
W_{\text{compute}}
=
\{w \mid \operatorname{domain}(w)=D_0
\land w\text{ 属于 fence 必须覆盖的在途写}\}.
\]

没有域隔离时，本地写与远端写都落在 \(D_0\)，保守集合可能同时包含两者。隔离后，通信写进入 \(D_1\)，计算侧 device-scope fence 不再为了同域累积性等待这些无关事务。

### 2.1 为什么跨域要提升到 system scope

domain 改变了 <code>thread_scope_device</code> 在该场景中的覆盖边界。一个 domain 中发出的 device-scope fence，不会把另一个 domain 的写纳入累积性。因此，若 remote-domain producer 的结果确实要交给 default-domain consumer，不能继续沿用只在单域语义下成立的 device-scope 交接。

正确原则是：

- **同一 domain 内**：device-scope fencing 仍足够；
- **不同 domain 间**：使用 system-scope fence 建立所需顺序；
- **无跨域数据依赖**：不要额外添加 system fence，否则会把已隔离的流量重新拉回等待路径。

这里的 system scope 是内存顺序要求，不代表所有访问都会离开 GPU，也不代表必须经过 CPU。其作用是跨过 domain 边界满足累积性。

### 2.2 domain 不是访问控制或资源分区

给 kernel 选择 remote domain **不会改变它可以合法访问哪些地址**。Memory Synchronization Domains 也不是：

- MIG 或进程隔离；
- HBM 容量、L2 cache set、SM 或 NVLink 带宽分区；
- 安全边界；
- stream 优先级或调度抢占机制；
- 自动发现 producer/consumer 依赖的运行时分析器。

它只影响写事务与 fence 的排序域。地址可达性、数据竞争、生命周期和跨设备映射仍由原有 CUDA 规则决定。

## 3. 逻辑域、物理域与软件栈组合

CUDA 暴露两个语义化的逻辑域：

- <code>cudaLaunchMemSyncDomainDefault</code>：默认计算流量；
- <code>cudaLaunchMemSyncDomainRemote</code>：预期包含远端内存访问的 kernel。

逻辑域不会直接锁死物理 ID。<code>cudaLaunchAttributeMemSyncDomainMap</code> 负责把 default/remote 映射到物理域，而 <code>cudaLaunchAttributeMemSyncDomain</code> 让单次 launch 选择逻辑域。

![逻辑域到物理域的映射与 NCCL 组合方式](./pic/logical-physical-domain-map.svg)

*图 2：底层库为 launch 标记语义逻辑域，高层应用或框架控制逻辑域到物理域的映射。Hopper 报告 4 个物理域；更早设备报告 1 个，接口仍可调用但两个逻辑域会退化到同一物理域。本站依据 NVIDIA CUDA Programming Guide 与 NCCL User Guide 原创绘制，未复用 NVIDIA 或第三方图形资产。许可：本站原创图，可在保留本文链接和来源说明的前提下引用。机制来源：[CUDA Programming Guide — Using Domains in CUDA](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/memory-sync-domains.html#using-domains-in-cuda)、[NCCL User Guide — NCCL_MEM_SYNC_DOMAIN](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-mem-sync-domain)。*

这个两级设计解决了库组合问题：

- NCCL、NVSHMEM 或底层通信库知道“这个 kernel 属于远端流量”，所以标记 logical remote；
- 训练框架或应用知道整个进程内的并发拓扑，所以决定 remote 最终落到哪个 physical domain；
- 库不必硬编码物理域编号，应用也不必重写每个库的 launch。

官方文档给出的默认行为是：未显式设置时选择 logical default；在拥有多个域的 GPU 上，默认映射为 default → 0、remote → 1。Hopper 提供 4 个物理域。<code>cudaDevAttrMemSyncDomainCount</code> 在 compute capability 9.0 之前的设备上返回 1，使同一套代码保持可移植，但不会获得域隔离收益。

## 4. CUDA Runtime 实现路径

### 4.1 先查询设备能力

~~~cpp
int device = 0;
int domain_count = 0;

cudaError_t st = cudaGetDevice(&device);
if (st != cudaSuccess) return st;

st = cudaDeviceGetAttribute(
    &domain_count,
    cudaDevAttrMemSyncDomainCount,
    device);
if (st != cudaSuccess) return st;

// domain_count > 1 才可能获得物理隔离收益。
~~~

不应只根据“程序在 Hopper 上运行”来分支。MIG、部署环境与后续架构都应由运行时查询结果决定。若 <code>domain_count == 1</code>，代码仍然可以设置 logical remote，但它最终只能与 default 映射到同一物理域。

### 4.2 为通信型 kernel 标记 remote

下面是带最小错误检查的 launch 骨架：

~~~cpp
__global__ void remote_write_kernel(float* dst, int n);

cudaError_t launch_remote(float* dst, int n, cudaStream_t stream) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeMemSyncDomain;
    attr.val.memSyncDomain = cudaLaunchMemSyncDomainRemote;

    cudaLaunchConfig_t config{};
    config.gridDim = dim3((n + 255) / 256);
    config.blockDim = dim3(256);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;

    cudaError_t st =
        cudaLaunchKernelEx(&config, remote_write_kernel, dst, n);
    if (st != cudaSuccess) return st;
    return cudaGetLastError();
}
~~~

这段代码只表达 launch 的语义归类。是否真的受益，取决于 remote kernel 是否产生会干扰另一条 fence 路径的并发远端事务。

### 4.3 在 stream 层设置映射

~~~cpp
cudaLaunchAttributeValue map{};
map.memSyncDomainMap.default_ = 0;
map.memSyncDomainMap.remote = 1;

cudaError_t st = cudaStreamSetAttribute(
    stream,
    cudaLaunchAttributeMemSyncDomainMap,
    &map);
~~~

自定义映射前必须确保物理 ID 小于 <code>domain_count</code>。一种更强的用法是按 stream 分区：stream A 把 default/remote 都映射到物理域 0，stream B 都映射到物理域 1。此时逻辑标签仍存在，但隔离策略由高层 stream 拓扑决定。

这两个属性也可用于单次 <code>cudaLaunchKernelEx</code> 和 CUDA Graph kernel node。需要特别注意：

- stream capture 会把 domain 相关属性复制进 graph node；
- graph 执行使用 node 自己的属性；
- graph launch 所在 stream 上后来设置的 domain 属性不会覆盖 node 中已经捕获的配置。

因此，修改 graph 外部 stream 的映射后，应检查捕获或实例化时的 node 属性，而不是假设下一次 graph launch 会自动继承。

## 5. NCCL 2.16+ 已经怎样使用它

NCCL User Guide 记录：从 NCCL 2.16 开始，在 CUDA 12.0 且 sm90 或更新架构上，<code>NCCL_MEM_SYNC_DOMAIN</code> 控制 NCCL kernel 的默认 Memory Sync Domain；默认值是 <code>cudaLaunchMemSyncDomainRemote</code>，即 1。目前文档列出的支持值为 0 和 1。

因此，常见 Hopper 训练栈的开箱行为是：

~~~text
application compute kernels -> logical default -> physical domain 0
NCCL communication kernels  -> logical remote  -> physical domain 1
~~~

这使框架无需逐个改写计算 kernel，就能把通信侧潜在的远端写流量从计算 fence 的同域等待集合中移开。

不要因为“0 看起来更默认”就长期设置 <code>NCCL_MEM_SYNC_DOMAIN=0</code>。该设置会让 NCCL 与应用计算重新落回同一逻辑域，可能恢复 fence interference。只有在以下情况下才值得做对照：

- 排查疑似跨域同步错误；
- 目标 GPU 只有一个物理域；
- 建立严格控制变量的性能基线；
- 应用已经用自定义 mapping 实现了另一种隔离布局。

环境变量应作为 benchmark 因子，而不是脱离证据的“优化开关”。

## 6. 工程落地流程

### 6.1 画出流量与同步边

先为每条并发路径记录：

| 路径 | 典型访问 | 建议逻辑域 | 与其他域是否有真实依赖 |
|---|---|---|---|
| 前向/反向计算 | 本地 HBM 读写 | default | 通过 collective 结果交接 |
| NCCL collective | peer/NIC 远端流量与本地缓冲区 | remote | collective 完成后返回计算 |
| checkpoint/host 协同 | system-visible 内存 | 依语义决定 | 常涉及 system scope |
| 自定义 NVSHMEM kernel | put/get/atomic | 通常 remote | 由协议逐边证明 |

域划分依据是“哪些事务不该进入另一条 fence 的保守等待集合”，不是简单按 stream 名称或 kernel 名称分类。

### 6.2 保留默认映射，先建立基线

对 NCCL 2.16+，先保留 remote 默认值。对自定义通信 kernel，再显式添加 remote launch attribute。第一轮不要同时更改 stream 依赖、消息分块、CUDA Graph、NCCL 算法和 domain mapping，否则无法归因。

### 6.3 审计跨域交接

逐条检查 producer/consumer：

1. producer 写了什么 payload；
2. 哪个 atomic、event、kernel 边界或 library completion 是 carrier；
3. producer 与 consumer 是否处于不同 physical domain；
4. 若跨域，是否按 CUDA 规则使用 system-scope fencing；
5. system scope 是否只放在真实交接处。

仅仅“两个 stream 最终同步了”不足以证明自定义 device-side 协议正确；必须明确同步原语的 scope 与发生顺序。

### 6.4 为单域设备保留退化路径

可移植实现不必禁止旧设备运行，但应记录 <code>domain_count</code>：

- 大于 1：启用并测量隔离；
- 等于 1：保留逻辑标记，预期无物理隔离；
- 自定义映射：先验证所有 ID 合法，再设置 stream 或 node 属性。

## 7. 性能与资源模型

Memory Synchronization Domains 不减少 kernel 的指令数、寄存器数或 shared memory，也不提升链路峰值带宽。它影响的是 fence 暴露时间。

设某次 fence 的完成时间近似为

\[
T_{\text{fence}}
\approx
T_{\text{base}}
+ \max_{w \in W} T_{\text{drain}}(w),
\]

其中 \(W\) 是 fence 必须覆盖的在途写集合。单域时

\[
W_{\text{single}}
=
W_{\text{local}}\cup W_{\text{remote}},
\]

隔离后的计算侧 device-scope fence 则近似为

\[
W_{\text{compute-domain}}
\approx
W_{\text{local}}.
\]

潜在收益上界来自被移出关键路径的远端排空时间：

\[
\Delta T_{\text{fence}}
\lesssim
\max T_{\text{drain}}(W_{\text{single}})
-
\max T_{\text{drain}}(W_{\text{local}}).
\]

这只是机制模型，不是可跨机器复用的性能数字。真实收益受 NVLink/PCIe/NIC 拓扑、通信协议、消息大小、并发强度、kernel 结束时刻和其他系统流量影响。

### 7.1 什么时候更可能受益

- 本地计算与远端通信确实并发；
- 通信产生持续的在途远端写；
- 计算关键路径包含 fence、原子发布或 kernel 尾部隐式 flush；
- 远端事务排空慢于本地 HBM 写；
- 原先的 fence 尾延迟能在 profile 中观察到；
- 跨域交接点少而清晰，不需要频繁 system-scope fence。

### 7.2 什么时候通常不会受益

- 没有并发通信；
- 设备只报告一个物理域；
- kernel 之间本来完全串行；
- 瓶颈是计算、HBM 带宽、occupancy 或网络峰值带宽；
- 通信结束早于计算 fence；
- 频繁的真实跨域依赖要求 system-scope fence，抵消了隔离空间。

domain 本身不占用额外寄存器或 shared memory；真正的资源成本来自为了建立跨域协议而增加的同步，以及错误映射导致的失效隔离。四个物理域也不意味着应把每条 stream 都分到独立域：域数量有限，映射应服务于少数可解释的干扰边界。

## 8. 如何证明收益

至少建立四组基线：

1. **无通信**：测计算 kernel 自身分布；
2. **串行通信**：保留通信量，但取消与计算的重叠；
3. **并发、单域**：计算与通信都映射到 physical domain 0；
4. **并发、双域**：计算 default → 0，通信 remote → 1。

除 domain 配置外，固定以下条件：

- 相同 GPU clocks、MIG/MPS 模式和进程布局；
- 相同 stream/event 依赖；
- 相同 collective、消息大小、NCCL 算法与协议；
- 相同 warm-up、迭代数和输入；
- 相同 CUDA Graph 使用方式；
- 相同 CPU 绑核与网络拓扑。

建议同时记录：

- 计算 kernel 尾部延迟与 P50/P95/P99；
- collective duration；
- 计算—通信 overlap 区间；
- 整体 step time；
- 无通信计算基线与串行基线；
- <code>cudaDevAttrMemSyncDomainCount</code>、CUDA/NCCL/driver 版本；
- 实际 <code>NCCL_MEM_SYNC_DOMAIN</code> 与自定义映射。

若双域只改善某个 fence-heavy kernel 的尾部，却没有改善 step time，说明关键路径可能在别处；若 collective 时间不变但 step time 下降，反而符合“减少 fence interference，而非提高链路带宽”的机制预期。

## 9. 局限与常见误区

1. **它不是通信加速器。** 域不会提升 NVLink、PCIe 或网络带宽。
2. **它不是地址隔离。** remote-domain kernel 仍可合法访问本地内存，default-domain kernel 也不会被禁止访问 peer 地址。
3. **它不自动修复 data race。** 错误的对象生命周期、scope 或原子协议仍然错误。
4. **跨域不能沿用 device-scope 交接。** 真实依赖需要 system-scope fencing。
5. **更多域不保证更快。** 映射冲突会让隔离失效，过度切分会增加推理和维护成本。
6. **旧设备只有退化语义。** 接口可用不等于拥有多个物理域。
7. **Graph 属性容易被误判。** 捕获进 node 的属性不会被 graph launch stream 的新设置覆盖。
8. **NCCL 默认值通常应保留。** 改成 0 会主动放弃默认隔离，除非有明确实验目的。
9. **收益依赖并发时序。** 通信没有与 fence 重叠时，不应期待变化。
10. **system scope 也有成本。** 只在跨域数据交接点使用，不要全局替换所有 device fence。

## 10. 实践检查表

- [ ] 运行时查询了 <code>cudaDevAttrMemSyncDomainCount</code>；
- [ ] 只在 domain count 大于 1 时期待物理隔离收益；
- [ ] 计算与通信流量的归类有明确依据；
- [ ] 自定义通信 kernel 使用 logical remote；
- [ ] default/remote 到 physical ID 的映射均在合法范围；
- [ ] 未把 domain 当作地址权限、cache 或带宽分区；
- [ ] 每条跨域 producer/consumer 边都已单独审计；
- [ ] 跨域依赖使用 system-scope fencing；
- [ ] 同域路径没有无必要地扩大到 system scope；
- [ ] CUDA Graph node 的捕获属性已经核对；
- [ ] NCCL 2.16+ 的 <code>NCCL_MEM_SYNC_DOMAIN</code> 值已记录；
- [ ] benchmark 包含无通信、串行、单域并发和双域并发四组；
- [ ] 除 domain 外，消息大小、stream 依赖和 NCCL 配置保持一致；
- [ ] 同时比较 fence/kernel 尾延迟与端到端 step time；
- [ ] 没有把“collective 更快”作为该机制生效的唯一判据；
- [ ] 正确性测试覆盖跨域交接、单域退化与 Graph 路径。

## 参考资料

1. NVIDIA, [CUDA Programming Guide — Memory Synchronization Domains](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/memory-sync-domains.html)
2. NVIDIA, [CUDA C++ Programming Guide 12.6 — Memory Synchronization Domains](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#memory-synchronization-domains)
3. NVIDIA, [CUDA Runtime API 12.6 — Data types used by CUDA Runtime](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__TYPES.html)
4. NVIDIA, [cudaLaunchMemSyncDomainMap Runtime API structure](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/structcudaLaunchMemSyncDomainMap.html)
5. NVIDIA, [NCCL User Guide — NCCL_MEM_SYNC_DOMAIN](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-mem-sync-domain)
6. NVIDIA, [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)
