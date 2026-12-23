---
title: PagedAttention：从 KV Block Table 到现代 vLLM Attention Backend
date: 2026-12-24
category: 深度学习系统
summary: 从三层地址空间、块生命周期与一次 decode step 出发，拆解 PagedAttention 如何连接调度器、KV-cache manager、block table 和可替换的 attention backend，并给出性能模型与实现检查表。
tags: LLM Serving, PagedAttention, KV Cache, vLLM, GPU Memory, CUDA
---

# PagedAttention：从 KV Block Table 到现代 vLLM Attention Backend

LLM 在线推理的显存问题，常被简化成一句“KV cache 太大”。真正困难之处不只在容量，还在于它的**动态生命周期**：请求长度未知、完成时间不同，continuous batching 每一步都可能加入、暂停或移除 sequence，parallel sampling 与 prefix reuse 又会让多个 sequence 暂时共享历史状态。

PagedAttention 的关键贡献，是把这类动态对象从“每个 sequence 一段连续大缓冲区”改写为一组固定容量的 KV block，并以每个 sequence 的 block table 完成逻辑地址到物理地址的映射。这样做不是在 GPU 上模拟操作系统换页，而是在 serving runtime 中建立一个稳定接口：上层负责分配、共享和回收 block，下层 attention backend 能依据 metadata 访问非连续的历史 K/V。

本文先建立容量与地址模型，再沿一次 decode step 跟踪 metadata，最后讨论现代 vLLM 中仍然稳定的抽象、已经变化的 kernel 实现，以及应该如何测量收益。

## 1. 动态 KV cache 为什么卡住可服务 batch

对一个 decoder-only Transformer，若每层有 \(H_{kv}\) 个 KV head、每个 head 的维度为 \(D_h\)，缓存元素占 \(b\) 字节，则单个 token 的 KV 容量近似为：

\[
B_{token}=2L H_{kv}D_h b
\]

其中 \(L\) 是层数，系数 2 对应 K 和 V。一个已生成或已处理 \(T\) 个 token 的 sequence 需要约 \(T B_{token}\) 字节；batch 中所有活跃 sequence 的 KV 总量则随各自长度独立增长。

这个关系揭示了几件容易混淆的事：

- GQA/MQA 通过减小 \(H_{kv}\) 直接降低每 token KV 容量，但不会消除动态分配问题。
- 降低 KV dtype 的字节数 \(b\) 能节省容量，但会引入量化、布局与 kernel 支持约束。
- 模型权重通常长期常驻，activation 多为一次前向内的短生命周期对象；KV cache 则跨 decode step 存活，是请求级状态。
- `free memory` 只是 allocator 视角。对 serving 系统更有意义的是“有效 token KV 字节 / 为 KV 保留的字节”，以及这些字节能否组成当前请求需要的可寻址空间。

若为每个请求按 `max_model_len` 预留连续区域，尚未到达的 token 会造成内部浪费；不同长度的连续区域反复分配与释放，又可能留下无法满足大块请求的空洞。于是设备上仍有空闲容量，调度器却未必能接纳新的长请求。

## 2. 三层地址空间：token、logical block 与 physical block

设每个 KV block 容纳 \(S\) 个 token。sequence 内 token 位置 \(t\) 先分解为：

\[
i=\left\lfloor\frac{t}{S}\right\rfloor,\qquad o=t\bmod S
\]

其中 \(i\) 是 logical block 编号，\(o\) 是 block 内偏移。随后用该 sequence 的 block table 查询 physical block ID：

\[
p=\operatorname{block\_table}_{seq}[i]
\]

最终 K/V 地址由 physical block \(p\)、层、KV head、block offset \(o\) 与 head dimension 共同确定。不同 logical block 不必在物理显存中相邻；固定大小的空闲 block 可以被任意 sequence 复用。

![PagedAttention 三层地址翻译：logical token block 经每个 sequence 的 block table 映射到离散 physical KV block](pic/pagedattention-address-translation.svg)

> **图 1 来源与许可：**依据 [PagedAttention 论文](https://arxiv.org/abs/2309.06180) 的机制与 [vLLM Paged Attention 文档](https://docs.vllm.ai/en/stable/design/paged_attention/)重新绘制；本站原创图，允许随本文转载并保留来源说明。

图 1 中，A、B、C 三个 sequence 都拥有独立 block table。逻辑上相邻的 A0、A1、A2 被映射到物理池中的 P6、P1、P7；这种离散性对上层 sequence 不可见。只有最后一个尚未填满的 block 存在最多 \(S-1\) 个 slot 的尾部浪费，已填满 block 不再因“为未来 token 预留”而空置。

这里必须划清术语边界：

| 名称 | 属于哪一层 | 本文含义 |
|---|---|---|
| KV block | serving runtime / KV cache | 固定数量 token 的 K/V 存储与分配单元 |
| CUDA thread block | GPU 执行模型 | 一组协作线程，不是 KV 的所有权单元 |
| GPU/OS page | 虚拟内存系统 | 地址翻译与驻留单元；PagedAttention 只借用了分页的思想 |

PagedAttention 的主数据路径不要求 GPU page fault、UVM migration 或 swap。把 KV block 称作“页”，描述的是逻辑到物理映射，而不是让操作系统接管 KV 生命周期。

## 3. 一次 decode step 中，谁生产、谁消费 metadata

一次 decode 并不是单个 attention kernel 的孤立调用。调度器、KV-cache manager 与 backend 必须对“本轮哪些 token 写到哪里、历史上下文从哪里读”达成一致。

![一次 decode step：scheduler、KV-cache manager、block metadata、attention backend 与物理 KV pool 的接力](pic/pagedattention-step-pipeline.svg)

> **图 2 来源与许可：**依据固定于 2026-12-24 的 [vLLM commit 06c84a7](https://github.com/vllm-project/vllm/commit/06c84a7be2b47a9f0602379de6d1d714d00be755) 中 KV-cache manager、block utilities、paged layout helper 与 Triton backend 的接口关系重新绘制；本站原创图，允许随本文转载并保留来源说明。具体 backend 与 metadata 字段会随版本变化。

工程上可把一次 step 拆成五段：

1. **scheduler 选择工作集。**根据 token budget、请求状态、SLO 与可用 KV 容量，决定本轮运行哪些 sequence、各处理多少 token。
2. **KV-cache manager 解析生命周期。**检查可复用的已计算 block，为新增 token 预留或分配 physical block，并维护 block 的占用、共享与回收状态。
3. **组装 backend metadata。**把 block IDs、sequence/context length、slot mapping 等 backend 所需描述打包。具体字段不是 PagedAttention 的永恒 API，逻辑含义才是。
4. **attention backend 写新 K/V、读历史 K/V。**新 token 的 K/V 写到指定物理 slot；历史 K/V 按 block table 间接寻址，完成 QK、softmax 与 V 聚合。
5. **提交状态与回收。**请求完成、被抢占或缓存条目失效时，runtime 更新引用关系并释放 block；这些更新必须与已经完成的 GPU 工作保持正确的事件顺序。

一个最小地址计算可以写成下面的伪代码。真实实现还要处理层布局、tensor parallel rank、vectorized load 和 backend 特定的 stride：

```text
logical_block = token_position // block_size
block_offset  = token_position %  block_size
physical_id   = block_table[sequence_id][logical_block]
kv_address    = layout(physical_id, layer, kv_head, block_offset, head_dim)
```

如果 scheduler 更新了 sequence length，却没有同步对应 block table；或者 allocator 在 GPU 尚未结束读取时就把 block 交给另一个请求，结果不是轻微性能下降，而是跨请求读取错误。生产 metadata、提交 kernel、回收所有权必须属于同一个正确性协议。

## 4. 共享、Copy-on-Write 与 prefix caching

分页后的固定 block 还带来一个重要能力：多个 sequence 的 block table 可以指向同一 physical block。但“共享”至少包含三种不同场景，不能混为一谈。

### 4.1 同一请求分叉后的历史共享

parallel sampling 或 beam search 在分叉前拥有相同历史。完整且只读的历史 block 可以由多个子 sequence 共同引用，避免复制全部 K/V。每个 block 需要引用计数或等价的所有权记录。

### 4.2 可写尾块与 Copy-on-Write

若分叉时最后一个 block 尚未填满，两个子 sequence 不能继续写同一个 slot。runtime 必须让写入方获得独占尾块，必要时复制已有内容，再更新它自己的 block table。这是 Copy-on-Write 的核心正确性边界：**只读历史可共享，可变尾部必须分离。**

### 4.3 跨请求 prefix caching

prefix caching 通过 block hash 或其他身份机制，让后来的请求命中已经计算的完整前缀 block。它还需要处理 token 序列、模型配置、adapter、cache salt、完整块粒度、淘汰策略等一致性条件。它与“同一请求分叉后共享历史”使用了相似的 block 引用能力，却不是同一个功能。

> [!WARNING]
> block hash 相同、内存地址相同或 token 文本看起来相同，都不能单独证明缓存可安全复用。缓存键必须覆盖所有会改变 K/V 结果的计算上下文；未填满的尾块通常也不能按完整前缀块的方式复用。

## 5. 从原始 CUDA kernel 到现代 backend

PagedAttention 论文发表于 2023 年，论文中的专用 CUDA kernel 是理解初始设计的重要材料，但不能直接当作现代 vLLM 的代码导览。当前 vLLM 文档已经明确提示：早期 `attention_kernels.cu` 的叙述仅用于解释历史实现，vLLM 已转向其他 attention backend。

截至本文核对的 commit `06c84a7be2b47a9f0602379de6d1d714d00be755`，以下分工更接近可维护的理解方式：

| 关注点 | 可核对的当前路径 | 稳定程度 |
|---|---|---|
| block 分配、命中、释放与请求状态 | `vllm/v1/core/kv_cache_manager.py` | 抽象稳定，策略与接口会演进 |
| block pool、hash 与 cache block 工具 | `vllm/v1/core/kv_cache_utils.py` | 机制稳定，字段会演进 |
| paged KV layout/helper | `vllm/v1/attention/ops/paged_attn.py` | 布局相关，不能等同完整 attention kernel |
| Triton attention backend | `vllm/v1/attention/backends/triton_attn.py` | backend 实现，变化较快 |

因此，最值得保留的设计边界不是某个 warp 如何分工，而是：

- runtime 能按 sequence 维护逻辑 block 到 physical block 的映射；
- allocator 能在调度约束下安全分配、共享与回收；
- backend 接收足够的 metadata，能正确消费非连续 KV；
- 具体 kernel 可以在 Triton、FlashAttention 或其他实现之间替换，只要满足相同语义。

源码链接应固定 commit，避免 `main` 漂移：[KVCacheManager](https://github.com/vllm-project/vllm/blob/06c84a7be2b47a9f0602379de6d1d714d00be755/vllm/v1/core/kv_cache_manager.py)、[KV cache utilities](https://github.com/vllm-project/vllm/blob/06c84a7be2b47a9f0602379de6d1d714d00be755/vllm/v1/core/kv_cache_utils.py)、[paged layout helper](https://github.com/vllm-project/vllm/blob/06c84a7be2b47a9f0602379de6d1d714d00be755/vllm/v1/attention/ops/paged_attn.py) 与 [Triton backend](https://github.com/vllm-project/vllm/blob/06c84a7be2b47a9f0602379de6d1d714d00be755/vllm/v1/attention/backends/triton_attn.py)。

## 6. GPU kernel 侧真正新增了什么

分页没有改变 attention 的数学定义，却改变了历史 K/V 的寻址方式。decode 阶段通常只有少量新 query，需要扫描较长上下文，算术强度偏低，性能容易受 HBM 流量、访存合并和归约组织限制。

backend 至少要解决以下问题：

- **间接寻址：**先读取 block ID，再定位 K/V。block table 的读取量通常不大，但会增加依赖链与地址计算。
- **合并访问：**相邻 lane 应尽量访问连续 K/V 元素；physical block 离散不等于 block 内访问也必须离散。
- **尾块 mask：**context length 可能落在 block 中间，最后一块的无效 slot 不能参与 softmax。
- **数值归约：**长上下文常采用分区 QK、online softmax 与跨分区归约，既要稳定又要控制中间 workspace。
- **GQA 复用：**多个 query head 共享较少的 KV head，布局与调度应减少重复加载，同时避免不必要的同步。

block size 是系统与 kernel 的共同参数。设平均 sequence 长度为 \(\bar{T}\)，block size 为 \(S\)，则仅考虑未填满尾块时，每个活跃 sequence 的浪费上界是 \(S-1\) 个 token slot；但把 \(S\) 调得很小，会增加 block table 长度、allocator 操作次数、metadata 传输与间接访问频率。不存在脱离模型、请求分布和 backend 的“最佳固定 block size”。

## 7. 性能与资源模型：不要只看 free memory

评估 PagedAttention，应把容量、调度、kernel 和服务指标分开：

| 层次 | 建议指标 | 回答的问题 |
|---|---|---|
| KV 容量 | 有效 token KV / 已保留 KV、尾块浪费、可驻留 sequence 数 | 分页是否提高了有效容量利用率 |
| allocator | 分配/释放延迟、block 命中率、引用计数与 hash 开销 | metadata 管理是否成为 CPU 瓶颈 |
| scheduler | 每 step token 数、running/waiting 请求数、抢占次数 | 额外容量是否真的转化为批处理机会 |
| attention kernel | latency、HBM bytes、带宽利用率、occupancy、workspace | 间接寻址和布局对 kernel 的代价是什么 |
| 端到端服务 | TTFT、TPOT、吞吐、P95/P99、SLO 达标率 | 系统是否让用户请求更快或承载更多负载 |

对比连续 KV 与 paged KV 时，至少固定模型与权重、KV dtype、tensor/pipeline parallel 配置、请求长度分布、arrival process、sampling 参数、调度 token budget 和 SLO。若 paged 方案只是因为能容纳更大 batch 而提高吞吐，就应报告为**容量与调度收益**，不能描述成“单个 attention kernel 加速”。

可用 Nsight Systems 检查 CPU metadata 准备、H2D 传输与 kernel launch 间隙；用 Nsight Compute 或 backend profiler 检查访存吞吐、warp stall、occupancy 和归约开销。两者要与 runtime 级 block 使用统计放在同一时间线解释。

## 8. 局限：PagedAttention 不解决什么

PagedAttention 主要解决动态 KV 的分配、共享和可寻址性，边界同样重要：

- 它不会消除标准 attention 随上下文长度线性读取历史 K/V 的成本。
- 它不是 KV quantization、CPU/NVMe offload、context parallel 或 sparse attention 的替代品，这些技术可以与分页组合。
- 固定块仍有尾部内部浪费，还要额外保存 block table、hash、引用状态、allocator reserve 与 backend workspace。
- 对短上下文、固定 batch、离线作业或 KV 占比较低的模型，metadata 与 backend 复杂度可能超过容量收益。
- 抢占与恢复、prefix eviction、多租户隔离和异步执行会扩大生命周期协议的状态空间，正确性测试不能只覆盖顺序 decode。

## 9. 实现与验证流程

从零实现时，推荐按“不变量优先”的顺序推进：

1. 定义 KV tensor layout、block size、可写尾块规则和 block 生命周期。
2. 实现固定 block pool 与 per-sequence block table，先用 CPU reference 验证地址翻译。
3. 加入 slot mapping 与 backend metadata，确保每个新 token 写入唯一且正确的位置。
4. 用连续 KV 的 reference attention 作为 correctness oracle，再优化 paged backend。
5. 最后加入共享、Copy-on-Write、prefix caching、抢占与异步回收；每加一种生命周期转换，都补充故障注入测试。

### 实践检查表

- [ ] 容量公式使用真实的层数、KV head 数、head dimension 与 KV dtype，而不是模型参数量的粗略比例。
- [ ] token 边界覆盖 \(S-1\)、\(S\)、\(S+1\) 与多个 block 的 context length。
- [ ] 每个 sequence 的 logical block 能唯一映射到有效 physical block，越界 ID 会被拒绝。
- [ ] 分叉后共享完整只读 block；写入未满尾块前完成 Copy-on-Write。
- [ ] prefix hit、partial hit、miss、hash collision 防护和 eviction 都有 oracle。
- [ ] 抢占、恢复、request teardown 与异步 GPU 工作之间有明确同步关系。
- [ ] 分配失败不会留下引用泄漏，重复释放能被检测。
- [ ] benchmark 同时报告 KV 利用率、scheduler 行为、kernel latency 与 TTFT/TPOT/吞吐。
- [ ] profiler 能区分 metadata 开销、HBM 读取、归约和 launch gap。
- [ ] 源码说明固定到 commit 或 release，不把历史 CUDA kernel 当成当前 backend。

## 10. 工程结论

PagedAttention 最有价值的地方，不是单独的一张 block table，也不是某一版 CUDA kernel，而是跨层协同：scheduler 决定谁运行，KV-cache manager 管理固定 block 的生命周期，block metadata 描述逻辑到物理映射，attention backend 则高效消费非连续 KV。

这套抽象把“连续大缓冲区是否足够”的问题，转化为“是否还有可分配 block，以及 backend 能否按 metadata 正确访问”的问题。它减少了按最大长度预留和可变连续区间带来的浪费，也为共享与 prefix reuse 提供了所有权基础；代价是更多 metadata、间接寻址和更复杂的生命周期协议。

因此，工程实现的正确顺序是：先确定 layout 与生命周期不变量，再设计 allocator 和 block table，最后选择或优化 backend。若顺序倒过来，kernel 可能很快，却会建立在不稳定甚至错误的缓存语义上。

## 参考资料

1. Woosuk Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), SOSP 2023, arXiv:2309.06180.
2. ACM Digital Library, [SOSP 2023 paper record](https://dl.acm.org/doi/10.1145/3600006.3613165), DOI: 10.1145/3600006.3613165.
3. vLLM Documentation, [Paged Attention](https://docs.vllm.ai/en/stable/design/paged_attention/), 含历史 kernel 说明与迁移提示，访问于 2026-12-24。
4. vLLM, [KVCacheManager at commit 06c84a7](https://github.com/vllm-project/vllm/blob/06c84a7be2b47a9f0602379de6d1d714d00be755/vllm/v1/core/kv_cache_manager.py), Apache-2.0.
5. vLLM, [KV cache utilities at commit 06c84a7](https://github.com/vllm-project/vllm/blob/06c84a7be2b47a9f0602379de6d1d714d00be755/vllm/v1/core/kv_cache_utils.py), Apache-2.0.
6. vLLM, [Paged-attention layout helpers at commit 06c84a7](https://github.com/vllm-project/vllm/blob/06c84a7be2b47a9f0602379de6d1d714d00be755/vllm/v1/attention/ops/paged_attn.py), Apache-2.0.
7. vLLM, [Triton attention backend at commit 06c84a7](https://github.com/vllm-project/vllm/blob/06c84a7be2b47a9f0602379de6d1d714d00be755/vllm/v1/attention/backends/triton_attn.py), Apache-2.0.
8. vLLM, [Apache License 2.0](https://github.com/vllm-project/vllm/blob/06c84a7be2b47a9f0602379de6d1d714d00be755/LICENSE).
