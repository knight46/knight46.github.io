---
title: GPUDirect RDMA 与 DMA-BUF：GPU 显存如何绕过 CPU 直达网卡
date: 2026-11-23
category: HPC / GPU 网络
summary: 从数据面、注册控制面、DMA-BUF 生命周期、PCIe 拓扑与同步语义出发，解释 GPUDirect RDMA 如何让网卡直接 DMA GPU 显存，并给出 NCCL、UCX 与 CUDA-aware MPI 的验证和调优流程。
tags: HPC, CUDA, GPUDirect RDMA, DMA-BUF, RDMA, NCCL, UCX, GPU Networking
---

# GPUDirect RDMA 与 DMA-BUF：GPU 显存如何绕过 CPU 直达网卡

多节点 GPU 训练里，“通信慢”常被简化成网络带宽不够。但传统跨节点路径还可能包含一段隐藏的数据搬运：

~~~text
GPU HBM → pinned host buffer → NIC → network
~~~

GPU 先经 PCIe 把数据写到 CPU 内存，网卡再读取同一份 payload。即使两段 copy 能流水执行，host buffer、CPU DRAM 带宽、额外同步和软件提交仍会进入关键路径。GPUDirect RDMA（GDR）试图把数据面缩短为：

~~~text
GPU HBM ↔ NIC DMA engine ↔ network
~~~

这不是绕过所有 CPU 工作，也不是 GPU 与网卡之间凭空多出一条专线。CPU 仍会创建 queue pair、注册内存、提交通信和处理控制逻辑；变化的是 bulk payload 不再必须经过 host bounce buffer。要让这条路径成立，CUDA、GPU 驱动、Linux 内存共享接口、RDMA 驱动、IOMMU/PCIe 拓扑和通信库必须共同建立地址映射与生命周期契约。

![Host staging、GPUDirect RDMA 与 DMA-BUF 生命周期](./pic/gpudirect-rdma-dmabuf-stack.svg)

> **图 1｜来源与许可：** 本站原创，依据 NVIDIA [GPUDirect RDMA 文档](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)、CUDA Driver API [Virtual Memory Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html) 与 Linux Kernel [DMA-BUF 文档](https://www.kernel.org/doc/html/latest/driver-api/dma-buf.html)整理；未复用或描摹第三方图像。原创站点内容，许可随本文使用。蓝色表示 payload 数据面，橙色表示注册/映射控制面，绿色表示 completion 与所有权交接。

## 1. 背景：host staging 为什么会成为瓶颈

假设消息大小为 S，忽略 overlap 时，传统 staging 路径的下界可粗略写成：

~~~text
T_stage ≳ S / B_GPU→host
        + S / B_host→NIC
        + L_copy + L_network
~~~

而 GDR 路径更接近：

~~~text
T_GDR ≳ T_register_amortized
      + S / min(B_PCIe_path, B_NIC, B_network)
      + L_submit + L_network
~~~

公式不是精确性能模型：PCIe 事务、双向流量、collective 算法和 pipeline 都会改变边界。但它说明 GDR 省掉的是 host payload staging，而不是网络延迟、NIC line rate、GPU memory traffic 或所有注册成本。

传统路径至少会让 CPU DRAM 承受一次 payload 写入和一次读取。多 GPU 同时通信时，这部分流量可能与数据加载、CPU 预处理和 NUMA 远端访问竞争。GDR 能降低 CPU DRAM traffic 与 CPU copy 开销，因此收益不仅可能表现为更高带宽，也可能表现为更低 CPU 占用和更稳定的尾延迟。

小消息则未必受益。若每次都重新 pin/map，注册固定成本可能大于省掉的 copy；通信库常为短消息选择 eager、LL/LL128、shared-memory 或 bounce 协议，为大消息再切到 rendezvous/zero-copy。观察到 staging 不等于配置错误，关键是它是否符合消息粒度和拓扑下的最优协议。

## 2. 一次 GDR 传输经过哪些层

以跨节点发送 GPU buffer 为例，控制流程可以拆成六步。

1. 应用把 GPU virtual address 交给 NCCL、UCX 或 CUDA-aware MPI。
2. 通信库识别 pointer 的 memory type，并选择 GPU-aware transport。
3. GPU memory 被 pin；内核路径把目标范围转换为 NIC 可访问的 DMA/I/O 地址。
4. RDMA stack 创建或命中 memory registration，生成 NIC 使用的访问权限和映射。
5. NIC DMA engine 直接读取 GPU memory，把 payload 组成网络 packet；接收方向则直接写入 GPU memory。
6. 网络 completion、通信库进度和 CUDA stream/event 共同完成 buffer 所有权交接。

这里至少有三个地址域：

| 地址域 | 使用者 | 作用 |
| --- | --- | --- |
| GPU virtual address | CUDA kernel、应用与通信库 | 标识 device buffer |
| CPU virtual address / file descriptor | host runtime 与共享接口 | 建立、传递或管理对象 |
| DMA / I/O virtual address | NIC 与 IOMMU | 发起 PCIe transaction |

“pointer 能被识别”只完成第一步。真正的 GDR 还要证明注册成功、transport 选择正确、NIC 能到达目标 GPU pages，并且 completion 之后的内存可见性满足应用契约。

## 3. 数据面与控制面必须分开

GDR 中的 direct 主要描述 payload 数据面。以下工作通常仍由 CPU 执行：

- 建立 RDMA connection、queue pair、completion queue 和 memory region；
- 查询 pointer 类型、执行 pin/map、维护 registration cache；
- 选择 NCCL channel、UCX lane 或 MPI transport；
- post work request、轮询或处理 completion；
- 处理错误、重试、fallback 与资源释放。

因此“CPU 使用率不为零”不能证明 GDR 未启用。反过来，通信库接受 GPU pointer 也不能证明 payload 没有经过 host。验收必须同时看 transport 日志、拓扑、硬件计数器和性能特征。

数据方向也要分开。NIC 读取 GPU memory 是 RDMA send/read 的一类事务，NIC 写入 GPU memory 是 receive/write 的另一类事务；两者可能受不同的 PCIe ordering、cache visibility 和同步点约束。只测单向 send bandwidth 不足以代表训练中的双向 collective。

## 4. PCIe BAR、IOMMU 与拓扑

NIC 要访问 GPU memory，必须有可达的 PCIe peer transaction 和有效 DMA mapping。历史实现常通过 GPU BAR aperture 暴露一部分显存窗口，再由 GPU driver 与 peer-memory client 管理页面和映射。窗口大小、page granularity、注册复用和 GPU 驱动能力都会影响成本；不能把 BAR 大小直接等同于可用显存大小。

IOMMU 提供隔离与地址转换，但错误的 passthrough、translation 或 device grouping 配置可能让 peer DMA 失败或绕远。PCIe Access Control Services（ACS）也可能把原本可在 switch 内完成的 peer traffic 重定向到 root complex。是否应调整 IOMMU/ACS 取决于平台支持、安全边界和厂商验证，不应为跑分直接关闭隔离。

常见拓扑从好到差并非一条绝对排序，但至少应区分：

- GPU 与 NIC 位于同一 PCIe switch；
- 位于同一 root complex，但跨 switch/upstream port；
- 跨 CPU socket 或经过互联；
- 虚拟机、容器或多租户环境中还存在额外 IOMMU/设备隔离。

nvidia-smi topo -m 是入口，不是结论。还应记录 NIC 的 PCI BDF、lspci tree、NUMA node、链路宽度/速率，并把通信线程绑到对应 NUMA node。相同 400 Gb/s 网卡，在不同 GPU-NIC 配对上可能得到完全不同的 GDR 带宽和 P99。

## 5. nvidia-peermem 与 DMA-BUF 两条内核路径

### 5.1 nvidia-peermem：厂商 peer-memory 协作

nvidia-peermem 是 NVIDIA GPU driver 与 Linux RDMA stack 之间的 peer-memory client。RDMA 驱动注册 GPU address range 时，通过该模块取得 GPU pages 对应的 DMA mapping，并在 deregistration 时解除映射和 pin。

这条路径部署成熟，但能力边界与 GPU driver、内核、rdma-core/OFED 和 HCA driver 组合相关。模块已加载不代表通信库一定选用了它，也不代表拓扑允许高效 peer transaction。

### 5.2 DMA-BUF：通用 buffer-sharing 对象

DMA-BUF 把共享对象与厂商私有回调解耦。核心角色是：

- **exporter**：拥有真实内存，导出 DMA-BUF file descriptor；
- **importer**：取得 fd，执行 attach，并为目标 device 建立 DMA mapping；
- **reservation / fence**：表达异步访问之间的同步关系；
- **detach / unmap / close**：结束映射与对象引用。

CUDA Driver API 的 virtual memory management 路径可以把满足条件的 GPU address range 导出为 CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD。应用或通信层必须先查询当前 device、driver 和 allocation 是否支持该 handle type；不能把任意 cudaMalloc pointer 都假设为可导出的 DMA-BUF。

DMA-BUF 的价值是使用 Linux 通用接口表达对象、attach/map 和同步生命周期，改善不同 driver 之间的可组合性。它不会自动：

- 消除 pin/map 与 memory registration 成本；
- 让跨 socket 拓扑变成本地 PCIe；
- 修复 ACS/IOMMU 或容器 device permission；
- 保证所有 CUDA allocation type 都可导出；
- 替应用完成 CUDA stream 与网络 completion 的所有权交接。

因此 DMA-BUF 与 nvidia-peermem 更适合被理解为两种内核集成路径，而不是“新接口必然全面替代旧接口”。部署时应依据当前 GPU driver、CUDA、内核、rdma-core、NIC driver 和通信库支持矩阵选择，不要混用来自不同版本指南的配置。

## 6. 注册缓存、lazy unpin 与协议阈值

一次直接传输的成本可拆为：

~~~text
T_total = T_pointer_detect
        + T_pin_and_map
        + T_MR_create
        + T_post
        + S / B_path
        + T_completion
~~~

若 buffer 会被反复用于 collective，registration cache 可以把 pin/map 与 MR 创建摊到多次传输。缓存 key 通常不只是数值地址，还可能包含 address range、allocation identity、device、access flags 和 mapping generation。只按 pointer 值缓存，在 allocator 释放后复用同一 virtual address 时会产生陈旧映射。

lazy unpin 可以减少频繁注册，但会延长 pinned mapping 的生命周期并占用 cache、BAR/IOMMU 或 driver 资源。缓存必须处理：

- cudaFree、VMM unmap 或 memory pool 回收；
- buffer 扩容、缩容和 virtual address 重用；
- GPU reset、context teardown 和 device hot error；
- fork、容器重启与进程异常退出；
- cache capacity、eviction 和并发引用计数。

协议阈值则在固定成本与 copy 成本间做选择。可以用近似交点理解：

~~~text
T_register_cached + S / B_GDR
    < T_bounce_fixed + S / B_stage
~~~

阈值不是跨机器常数。GPU/NIC 拓扑、message size distribution、并发 flow 数、registration cache hit rate 与 collective 算法变化后，都应重新扫描。

GDRCopy 也不要与 GPUDirect RDMA 混淆。GDRCopy 面向 CPU 对 GPU memory 的低延迟 load/store 映射，常用于小控制消息；GPUDirect RDMA 的 payload mover 是 NIC DMA engine。两者可以同时出现在一个通信栈中，但解决的不是同一个数据面。

## 7. 正确性：completion 不等于 CUDA 可见

最危险的错误不是传输失败，而是“多数时候数据正确”。网络 completion、CUDA stream ordering 和 GPU memory visibility 是不同层次：

- RDMA completion 说明 work request 达到其 verbs 定义的完成条件；
- CUDA event 只对进入相应 CUDA stream 的工作建立顺序；
- 外部 device 写入 GPU memory 后，正在并发运行的 kernel 不应在没有明确同步契约时读取同一范围；
- 发送方向也必须保证 producer kernel 完成写入后，NIC 才获得 buffer 所有权。

可靠状态机应显式表示所有权：

~~~text
GPU_PRODUCING
  → CUDA completion
  → NIC_OWNS_SEND_BUFFER
  → RDMA completion
  → GPU_CAN_REUSE
~~~

接收方向则是：

~~~text
NIC_WRITING
  → RDMA completion
  → required CUDA/device synchronization
  → GPU_CONSUMING
~~~

具体 fence、flush 或 stream integration 必须以当前 CUDA、通信库和 device API 契约为准，不能发明一个跨版本“万能同步”。尤其要谨慎处理 managed memory、异步 allocator、VMM remap、同一 buffer 的重叠读写以及 kernel 与 NIC 并发访问。

## 8. NCCL、UCX 与 CUDA-aware MPI：能运行不等于走 GDR

### 8.1 NCCL

NCCL 会依据拓扑、network plugin、message size 与 collective algorithm 选择 channel 和 transport。GPU buffer 的 all-reduce 成功，只能证明存在一条正确路径；它可能是 GDR，也可能是 host staging fallback。

验证时应保留 NCCL debug 日志，观察 network transport、GPU Direct RDMA capability、DMA-BUF 使用情况和拓扑决策。NCCL_NET_GDR_LEVEL、NCCL_DMABUF_ENABLE 等变量具有版本语义，只有在对应版本文档明确支持时才应设置；不应复制旧博客中的环境变量组合当作通用答案。

### 8.2 UCX

UCX 把 CUDA memory type detection、copy transport、RDMA lane、registration cache 和 protocol selection 组合起来。UCX 能识别 GPU pointer，不代表跨节点 lane 已使用 GDR。应同时检查 ucx_info -d、运行日志、实际选择的 transport 与 rendezvous protocol，并区分 cuda_copy、cuda_ipc 和网络 RDMA 的职责。

手工设置 UCX_TLS 容易意外排除辅助 transport 或 memory support。生产配置应从默认自动选择建立基线，再用最小变量做 A/B，而不是一次固定整套 allowlist。

### 8.3 CUDA-aware MPI

CUDA-aware MPI 的核心承诺是 MPI API 能接受 device pointer，省去应用显式 staging。跨节点是否走 GDR，仍取决于 MPI 的 PML/MTL/BTL、UCX/OFI 集成、驱动、NIC 和拓扑。Open MPI、MPICH 派生实现与厂商 MPI 的能力和诊断方式也不同。

最可靠的观察顺序是：

~~~text
pointer 被识别
  → transport/protocol 被选中
  → memory registration 成功
  → topology 合理
  → low-level benchmark 符合预期
  → application critical path 改善
~~~

## 9. 工程流程：从 capability 到端到端验证

### 第一步：冻结软件与硬件矩阵

记录 GPU、NIC、PCI BDF、firmware、GPU driver、CUDA、kernel、rdma-core/OFED、NCCL、UCX、MPI 和容器 runtime 版本。先查对应版本支持矩阵，再决定 nvidia-peermem 或 DMA-BUF 路径。

### 第二步：证明 kernel path 与 capability

检查模块和 device capability；若使用 DMA-BUF，验证 allocation 与 handle type 可导出、fd 可被目标 importer attach/map，并完整测试失败清理。若使用 nvidia-peermem，确认模块与 RDMA driver 组合匹配。不要同时修改多个 kernel/driver 参数。

### 第三步：建立拓扑地图

把 GPU、NIC、PCIe switch、root complex 与 NUMA node 画成表。逐一测试本地与远端配对，记录链路宽度、吞吐、延迟和 CPU DRAM traffic。拓扑差异应进入调度或 rank placement，而不是留给随机枚举顺序。

### 第四步：从最小微基准开始

固定一个 GPU、一个 NIC、一个 peer，分别扫描：

- host buffer 与 device buffer；
- send/receive、read/write 与双向流量；
- 1 B 到大消息的 size sweep；
- 单 flow 与多 flow；
- 冷注册、热 registration cache；
- nvidia-peermem、DMA-BUF 与受控 staging fallback。

每次只改变一个变量，并验证 payload 内容，而不是只看 GB/s。

### 第五步：进入通信库

依次验证 UCX/NCCL/MPI 日志中的 pointer type、transport、protocol、registration 和 fallback。保留默认策略基线，再逐项调 GDR level、rendezvous threshold、rail/channel、affinity 与 cache。每次改动都同时测 bandwidth、latency、P99 和 CPU。

### 第六步：回到应用关键路径

把通信放回训练 step 或科学计算迭代，检查 overlap 是否真实发生。GDR 可能降低 CPU staging，却与 kernel 争用 PCIe/HBM；microbenchmark 提升不保证 step time 同比例改善。最终指标应是 samples/s、iteration time、scaling efficiency 或 solver time-to-solution。

## 10. 性能与资源模型

大消息稳态带宽可近似受最窄环节限制：

~~~text
B_effective ≤ min(
  B_GPU_memory_endpoint,
  B_PCIe_GPU_path,
  B_PCIe_NIC_path,
  B_NIC_line_rate,
  B_network_fabric
)
~~~

多 flow 时还要加入共享上行链路、switch oversubscription、NIC queue、GPU copy/memory subsystem 与 collective algorithm。资源预算至少包含：

~~~text
M_registered ≈ N_buffers × buffer_size
MR_count     ≈ active_ranges + cached_ranges
Q_work       ≈ QP_count × queue_depth
~~~

注册范围越多，cache lookup、MR 数量和 driver bookkeeping 越重；范围越大，pin 资源和失效成本越高。合并 buffer 可以提高 cache hit rate，但也可能扩大生命周期和显存占用。

建议同时报告：

| 维度 | 指标 |
| --- | --- |
| 网络 | uni/bi-directional bandwidth、message rate、P50/P99 latency |
| GPU/PCIe | PCIe Rx/Tx、HBM traffic、GPU active、拓扑 hop |
| CPU | CPU utilization、CPU DRAM bandwidth、NUMA remote traffic |
| 注册 | cold/hot registration latency、cache hit、MR 数、eviction |
| 通信库 | transport、protocol、GDR/fallback 比例、错误/重试 |
| 应用 | iteration time、overlap、scaling efficiency、尾部抖动 |

## 11. 局限与失败边界

GDR 更适合大块、可复用、跨节点的 GPU resident buffer，以及 CPU staging 或 CPU DRAM 已进入瓶颈的工作负载。以下场景收益有限或风险更高：

- 小消息由固定注册、doorbell 和 completion 成本主导；
- GPU 与 NIC 跨 socket，peer path 比 staging 更差；
- kernel 已饱和 HBM/PCIe，网络 DMA 与计算发生资源竞争；
- buffer 生命周期短、地址频繁重用，registration cache 命中低；
- managed memory 迁移或异步 allocator 让所有权难以追踪；
- 虚拟化/IOMMU 安全策略不允许所需 peer mapping；
- 通信库 fallback 可用但不可观测，性能回归被静默掩盖；
- 驱动、内核或 OFED 升级改变 DMA-BUF/peer-memory 兼容性。

另外，GDR 不是 GPUDirect Storage、CUDA IPC、NVLink、GDRCopy 或 GPU-initiated networking 的同义词。它们可能组合使用，但端点、传输介质和控制主体不同。

## 12. 实践检查表

### 路径与正确性

- [ ] GPU、NIC、driver、CUDA、kernel、rdma-core/OFED 与通信库版本已冻结。
- [ ] 已明确使用 nvidia-peermem 还是 DMA-BUF，并通过当前版本 capability 检查。
- [ ] GPU pointer 识别、pin/map、MR 创建和 transport selection 都有证据。
- [ ] send 与 receive 两个方向都验证 payload 内容和 completion 语义。
- [ ] producer kernel、NIC ownership、consumer kernel 之间有明确状态机。
- [ ] free/unmap/detach/close 顺序明确，错误路径不会留下陈旧 mapping。
- [ ] fallback 可观测，并在验收中与 direct path 分开统计。

### 性能与资源

- [ ] GPU-NIC PCIe、NUMA、ACS/IOMMU 路径已记录并纳入 rank placement。
- [ ] host/device buffer、冷/热注册、单/双向、小/大消息均有基线。
- [ ] registration cache 的 hit、capacity、eviction 与 address reuse 已验证。
- [ ] 扫描过 protocol threshold、queue depth、channel/rail 和 CPU affinity。
- [ ] 同时报告吞吐、P99、CPU DRAM、PCIe/HBM 与显存占用。
- [ ] 通信与 kernel overlap 已放回应用 timeline 检查资源竞争。
- [ ] 升级 GPU driver、kernel、OFED 或通信库后会执行完整回归。

## 结论

GPUDirect RDMA 的本质不是“网卡认识 CUDA pointer”，而是跨设备 DMA 的地址转换、内存注册、生命周期管理和同步契约。它通过消除 host bounce buffer 缩短 payload 数据面，但 CPU 仍负责大量控制工作，性能仍受 PCIe 拓扑、注册成本、协议阈值和应用 overlap 约束。

DMA-BUF 把 GPU memory 共享更好地纳入 Linux 通用 buffer-sharing 模型，改善了 driver 之间的接口边界；它并不会替代拓扑设计、registration cache 或正确性验证。工程上的稳妥顺序始终是：**先证明数据路径，再证明所有权与可见性，最后调阈值、缓存和亲和性。**

## 参考资料

1. NVIDIA. *GPUDirect RDMA Documentation*. <https://docs.nvidia.com/cuda/gpudirect-rdma/index.html>
2. NVIDIA. *CUDA Driver API — Virtual Memory Management*. <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html>
3. Linux Kernel. *Buffer Sharing and Synchronization (DMA-BUF)*. <https://www.kernel.org/doc/html/latest/driver-api/dma-buf.html>
4. NVIDIA. *NCCL Troubleshooting*. <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html>
5. NVIDIA. *NCCL Environment Variables*. <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
6. OpenUCX. *Frequently Asked Questions — GPU support*. <https://openucx.readthedocs.io/en/master/faq.html#gpu-support>
7. Open MPI. *GPU-aware Support*. <https://docs.open-mpi.org/en/v5.0.x/tuning-apps/networking/cuda.html>
