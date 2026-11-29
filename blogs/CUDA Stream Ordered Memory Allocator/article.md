---
title: CUDA Stream-Ordered Memory Allocator：把显存生命周期放回 Stream 时间线
date: 2026-11-30
category: CUDA
summary: 从 happens-before、memory pool 复用与回收策略出发，系统解释 cudaMallocAsync/cudaFreeAsync 的正确性边界、性能模型、多 Stream、多 GPU 与 IPC 工程方法。
tags: CUDA, cudaMallocAsync, Memory Pool, GPU Memory, Performance
---

# CUDA Stream-Ordered Memory Allocator：把显存生命周期放回 Stream 时间线

复杂 CUDA 程序的显存分配并不只发生在初始化阶段。计算库需要临时工作区，动态 shape 会改变 buffer 大小，流水线各阶段也会独立创建和销毁中间结果。如果所有组件都直接调用 `cudaMalloc`/`cudaFree`，局部生命周期就很难组合成连续的异步时间线。

传统 `cudaFree` 尤其容易进入关键路径：为了确认没有 GPU 工作仍访问该地址，运行时可能等待先前工作完成。一个局部释放因而可能暴露设备级同步成本，破坏 kernel、拷贝和通信的重叠。

CUDA stream-ordered memory allocator 用 `cudaMallocAsync`、`cudaFreeAsync` 与 memory pool 改写这套协议。分配和释放成为 stream 中有顺序的位置；正确性由 happens-before 关系证明，性能则来自避免隐式全局等待以及复用 pool 已保留的显存。它不是会自动修复生命周期错误的“更快 malloc”，而是一套需要显式设计依赖图的显存生命周期机制。

![传统分配释放与 stream-ordered 生命周期时间线](./pic/stream-ordered-allocator-timeline.svg)

*图 1：传统释放路径与 stream-ordered 跨 stream 生命周期对比。下半部分只有在 `ready`、`done` 两条事件依赖完整时才正确。图源与许可：本站原创，许可随本文使用；依据 NVIDIA [Stream Ordered Memory Allocator API](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY__POOLS.html) 与 [技术博客 Part 1](https://developer.nvidia.com/blog/using-cuda-stream-ordered-memory-allocator-part-1/) 整理，未复用或描摹第三方图像。*

## 1. 背景：分配器为什么进入 GPU 关键路径

`cudaMalloc`/`cudaFree` 提供易懂的全局生命周期：分配后各 stream 可以使用指针；释放时，运行时必须避免飞行中的工作访问失效地址。这在简单程序里安全，却给可组合软件带来三个限制：

1. 库函数无法只用自己的 stream 表达临时 buffer 的完整生命周期，只能要求调用者预分配，或承担同步式分配释放成本；
2. 频繁把物理显存交还驱动、随后重新取得，会重复支付分配器、页映射与 bookkeeping 成本；
3. 旧代码可能无意依赖 `cudaFree` 的同步，替换 API 后隐藏竞态才暴露出来。

stream-ordered allocator 将问题拆成两层：**时间语义**要求 allocation、访问和 free 在 stream 依赖图中形成合法顺序；**资源策略**由 memory pool 决定空闲块能否复用、保留多少，以及何时把 backing memory 归还系统。

必须区分三个时刻：API 在 host 上返回、操作在 stream 顺序中生效、物理显存最终从 pool 释放给 OS/driver。三者通常并不相同。

## 2. 机制：allocation/free 是时间线上的操作

### 2.1 同一 Stream：最简单的合法区间

```cpp
void* ptr = nullptr;
cudaMallocAsync(&ptr, bytes, stream);
kernel<<<grid, block, 0, stream>>>(ptr);
cudaFreeAsync(ptr, stream);
```

关键不是 host 调用顺序，而是三个操作被排入同一 stream：kernel 位于 allocation 之后、free 之前。`cudaMallocAsync` 返回指针不等于所有 stream 立即可用；`cudaFreeAsync` 返回也不等于 backing memory 已交还系统。可见性由 stream ordering 决定。

### 2.2 跨 Stream：必须闭合 happens-before 链

在 stream A 分配、stream B 使用、再回到 A 释放，需要两条方向相反的依赖：

```cpp
cudaMallocAsync(&ptr, bytes, streamA);
cudaEventRecord(ready, streamA);

cudaStreamWaitEvent(streamB, ready);
kernel<<<grid, block, 0, streamB>>>(ptr);
cudaEventRecord(done, streamB);

cudaStreamWaitEvent(streamA, done);
cudaFreeAsync(ptr, streamA);
```

`ready` 证明 B 不会在 allocation 生效前访问；`done` 证明 A 不会在 B 完成前 free。遗漏任意一条都会形成 use-before-allocation 或 use-after-free。两个 CUDA API 即使在同一 CPU 线程中先后调用，也不能替代跨 stream 的设备端依赖。

fan-out 场景必须等待**所有**消费者。若 B、C 两条 stream 都读取同一 buffer，释放 stream 需要位于两条完成事件之后；只等待其中一条，生命周期证明仍不完整。

pool 还可能把刚释放的块快速交给后续 allocation，甚至返回相同虚拟地址。这只表示存储空间可复用，不表示旧数据有效，也不会为新对象建立同步。

## 3. Memory Pool：性能真正来自哪里

支持该特性的 device 有 default memory pool，也可用 `cudaMemPoolCreate` 创建显式 pool。`cudaMallocAsync` 通常从当前 device pool 取空间；`cudaMallocFromPoolAsync` 显式指定 pool。pool 把“应用已释放”与“驱动已回收”解耦：free 后的块先进入可复用集合，后续请求命中时无需再次扩展 driver backing。

![CUDA memory pool 生命周期与回收策略](./pic/cuda-memory-pool-lifecycle.svg)

*图 2：pool 中 live、reusable 与 driver backing 的关系。同步点只提供执行回收策略的机会；是否保留、释放或显式 trim 由 pool 属性与资源压力共同决定。图源与许可：本站原创，许可随本文使用；依据 NVIDIA [Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY__POOLS.html) 与 [技术博客 Part 2](https://developer.nvidia.com/blog/using-cuda-stream-ordered-memory-allocator-part-2/) 整理，未复用或描摹第三方图像。*

### 3.1 四组指标要成对观察

- `cudaMemPoolAttrReservedMemCurrent`：pool 当前从系统保留的 backing memory；
- `cudaMemPoolAttrUsedMemCurrent`：当前 live allocation 使用的字节数；
- `cudaMemPoolAttrReservedMemHigh`：reserved 历史高水位；
- `cudaMemPoolAttrUsedMemHigh`：used 历史高水位。

可用近似关系理解空闲容量：

```text
reusable_bytes ≈ reserved_current - used_current
```

它不是严格的最大连续可分配块，因为对齐、粒度、碎片与内部元数据仍会影响结果。`used_current` 下降但 `reserved_current` 不变，通常表示块仍驻留在 pool；两者一起下降才更接近 backing 已回收。

### 3.2 Release Threshold 是驻留与抖动的旋钮

`cudaMemPoolAttrReleaseThreshold` 表示在适当同步机会后，pool 希望保留的可释放显存目标。阈值小，更愿意把空闲显存还给系统，但下一轮突发分配可能重走 driver 路径；阈值大，steady state 更稳定，却会增加驻留显存并影响同卡任务。

阈值不是硬性配额，也不是 allocation 上限。应用需要主动降低保留量时，可调用：

```cpp
cudaMemPoolTrimTo(pool, min_bytes_to_keep);
```

`trim` 只能尽量收缩 pool，不能回收 live allocation。高水位属性可按 API 契约重置，适合分阶段观测峰值。

### 3.3 三类 Reuse 策略

- `cudaMemPoolReuseFollowEventDependencies`：沿 event dependency 识别安全复用；
- `cudaMemPoolReuseAllowOpportunistic`：复用已经完成、但无显式依赖的释放；
- `cudaMemPoolReuseAllowInternalDependencies`：必要时允许 allocator 插入内部依赖促成复用。

它们会改变复用机会与依赖图的可观察性。需要严格控制 stream 拓扑或调试竞态时，应显式读取并设置策略，再用 timeline 验证，不要假设所有 CUDA 版本和 pool 都采用相同默认值。

## 4. 工程流程：从能力探测到局部迁移

先确认设备支持：

```cpp
int supported = 0;
cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device);
if (!supported) {
    // 使用预分配或现有同步分配路径
}
```

能力探测必须与错误处理进入生产路径。编译时 CUDA 支持 API，不代表运行节点的 device、driver 与容器栈行为相同。

推荐迁移顺序：

1. 选择生命周期完全位于单一 stream 的临时工作区；
2. 将 allocation、全部访问和 free 放入同一 stream；
3. 预热多轮，让 pool 达到稳定容量；
4. 用 Nsight Systems 检查 host 阻塞和意外 device synchronization；
5. 再扩展到跨 stream，逐条加入 event dependency；
6. 最后调整 release threshold、reuse 属性和显式 pool。

长生命周期服务可为 request class、模型实例或计算阶段创建独立 pool，以便分别设置策略和观测高水位。但 pool 过多会形成独立保留与碎片，合理边界应对应资源所有权或明显不同的峰值周期，而不是每条 stream 一个 pool。

## 5. 性能与资源模型

allocator 优化不能只看一次 API 延迟。每轮分配相关成本可粗略表示为：

```text
T_allocator ≈ N_grow × T_driver_grow
            + N_release × T_driver_release
            + T_dependency + T_fragmentation + T_contention
```

stream ordering 主要减少传统 free 暴露的全局等待；pool reuse 降低 `N_grow` 与 `N_release`。如果 workload 每轮在同步点释放全部空闲容量，下一轮又扩展，即使 API 名称带 Async，也会产生抖动。

| 维度 | 建议指标 | 目的 |
| --- | --- | --- |
| 延迟 | allocation/free host latency、迭代 P50/P99 | 判断尾延迟是否受增长或回收影响 |
| 时间线 | device sync、stream wait、空洞 | 确认没有隐藏依赖 |
| 容量 | used/reserved current 与 high watermark | 区分 live 数据、缓存和峰值 |
| 驱动路径 | grow/trim 次数、首次与稳态迭代 | 判断是否真正命中复用 |
| 应用 | step time、吞吐、并发度 | 防止微基准优化伤害整体 |

测试至少分 cold、warm 与 pressure 三类：cold 测首次扩展，warm 测稳定复用，pressure 与同卡其他负载共同运行。报告必须附带 GPU、driver/CUDA、尺寸分布、stream 拓扑、同步边界与 pool 属性，不能把官方样例中的加速比泛化。

## 6. 正确性陷阱与迁移边界

### 6.1 旧代码可能依赖 `cudaFree` 同步

典型反模式是启动 kernel 后调用 `cudaFree`，再让 host 或另一条 stream 假定 kernel 已完成。过去能工作，可能只是依赖释放副作用。改成 `cudaFreeAsync` 后，这个假设不成立。

迁移前应审计 allocation/free 附近的 host 读取、计时、stream/event 销毁、library handle、communicator、host metadata 复用和错误路径。真正需要等待时，应使用与依赖匹配的 event 或同步，而不是借 allocator 产生副作用。

### 6.2 混用同步与异步 API 要按契约处理

CUDA 支持部分同步/异步分配释放组合，但保证并不对称。对 async allocation 使用同步释放前，应用必须先证明相关异步工作已完成，不能假设 `cudaFree` 会替它补齐同步。迁移期最稳妥的规则是同一对象保持成对 API，并记录 allocator kind、pool、allocation stream 和最后使用事件。

第三方库返回的指针也不能凭地址猜所有权。若库未声明由谁释放、使用哪种 allocator 及何时完成访问，调用者不应擅自纳入自己的 pool 生命周期。

### 6.3 错误路径仍须有序

kernel launch 失败、请求取消或上层异常不会让已入队操作自动消失。清理逻辑必须知道哪些 stream 可能访问 buffer，并在合法依赖之后 enqueue free。不要在 host 异常处理器中无条件释放仍可能被 GPU 使用的 async 指针。

## 7. 多 GPU：访问权限属于 Pool

对 memory pool allocation，应通过 `cudaMemPoolSetAccess` 和 `cudaMemAccessDesc` 为目标 device 配置权限，而不是照搬 `cudaDeviceEnablePeerAccess` 的直觉。前提仍是 `cudaDeviceCanAccessPeer` 与硬件拓扑支持。

流程是：取得 owning device 的 pool，验证 peer capability，为 pool 设置目标 device 读写权限，在 event 图中建立 allocation、远端访问与 free 的完整顺序，生命周期结束后按需撤销访问。权限只解决“能否访问”，不解决“何时访问”；owner 必须等待所有设备的消费者完成后才能 free。

## 8. IPC：共享 Pool 与共享 Pointer 是两层协议

跨进程共享需要显式创建可导出的 pool，并在 `cudaMemPoolProps` 中选择平台支持的 shareable handle type。典型流程分两层：

1. owner 用 `cudaMemPoolExportToShareableHandle` 导出 pool，peer 用 `cudaMemPoolImportFromShareableHandle` 导入；
2. owner 用 `cudaMemPoolExportPointer` 导出具体 allocation，peer 用 `cudaMemPoolImportPointer` 取得本进程地址。

默认 device pool 不应被假定为可导出。更重要的是，CUDA stream ordering 不会自动跨进程；仍需受支持的 IPC event、外部 semaphore 或通信协议表达“allocation 已就绪”“访问已结束”“owner 可以 free”。pool handle、pointer import、device access 和执行完成是四个不同状态。

## 9. 局限：什么时候它不是答案

- 峰值由 live tensor 决定时，pool 不能创造额外显存；
- 生命周期图不完整时，allocator 不会发现遗漏的跨 stream 消费者；
- 尺寸离散且碎片严重时，reserved 很高仍可能无法满足大块请求；
- 多租户要求快速让渡显存时，过高 threshold 会损害整机公平性；
- 短命进程只运行一次时，预热和稳态复用可能无法摊销；
- 框架已有缓存分配器时，叠加两层缓存可能增加驻留量；
- 需要确定的实时释放点时，async free 与策略回收不等于显存立刻归还系统。

## 10. 实践检查表

### 正确性

- [ ] 检查 `cudaDevAttrMemoryPoolsSupported` 并保留 fallback。
- [ ] 每个 allocation 有明确的 pool、allocation stream 和释放点。
- [ ] 所有首次访问 happens-after allocation。
- [ ] free happens-after 所有 stream、device、进程中的最后访问。
- [ ] fan-out 消费者全部汇合；错误路径不会提前释放。
- [ ] 不依赖旧 `cudaFree` 的同步副作用。
- [ ] IPC 的 handle、pointer、权限和完成协议分别验证。

### 性能与资源

- [ ] 分开测量 cold、warm 与 memory-pressure 场景。
- [ ] 同时记录 used/reserved current 与 high watermark。
- [ ] threshold 与峰值、同卡共存策略匹配。
- [ ] 用 Nsight Systems 检查同步与 timeline 空洞。
- [ ] 统计 grow、trim、尾延迟和 OOM，而不只看平均 API 时间。
- [ ] 显式记录 reuse 属性和框架缓存分配器边界。

### 回归

- [ ] 覆盖单 stream、跨 stream fan-out、多 GPU 与失败清理。
- [ ] 使用 compute-sanitizer 和压力测试检查非法访问与竞态。
- [ ] 固定 GPU、driver、CUDA、尺寸分布和拓扑后再比较性能。
- [ ] 升级 CUDA 或框架后重新验证内存曲线和 timeline。

## 小结

CUDA stream-ordered allocator 的核心，是把显存对象的出生、使用和死亡放回 CUDA 时间模型。`cudaMallocAsync`/`cudaFreeAsync` 让库与应用用 stream ordering 表达局部生命周期；memory pool 把逻辑释放与物理回收分离，以保留容量换取稳定复用。

正确迁移应先证明 happens-before，再讨论 threshold 和复用策略；先观察 `used` 与 `reserved`，再解释显存增长；先用完整应用时间线验证，再引用微基准。依赖图、资源策略与 telemetry 三者同时成立时，它才会成为可控的性能基础设施。

## 参考资料

- NVIDIA. CUDA Runtime API — Stream Ordered Memory Allocator. <https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY__POOLS.html>
- NVIDIA. CUDA C++ Programming Guide — Stream-Ordered Memory Allocator. <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#stream-ordered-memory-allocator>
- NVIDIA Technical Blog. Using the NVIDIA CUDA Stream-Ordered Memory Allocator, Part 1. <https://developer.nvidia.com/blog/using-cuda-stream-ordered-memory-allocator-part-1/>
- NVIDIA Technical Blog. Using the NVIDIA CUDA Stream-Ordered Memory Allocator, Part 2. <https://developer.nvidia.com/blog/using-cuda-stream-ordered-memory-allocator-part-2/>
