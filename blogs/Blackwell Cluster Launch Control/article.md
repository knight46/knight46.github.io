---
title: Blackwell Cluster Launch Control：让 CUDA Block 在硬件调度器里工作窃取
date: 2026-12-05
category: CUDA 高性能计算
summary: 系统解释 Blackwell Cluster Launch Control 如何取消尚未启动的 CTA/cluster、返回被取消的 blockIdx，并用 mbarrier 与 async proxy fence 构建可抢占的持久化工作循环；同时给出性能模型、实现流程与验证清单。
tags: CUDA, Blackwell, Cluster Launch Control, Work Stealing, Persistent Kernel, GPU Scheduling
---

# Blackwell Cluster Launch Control：让 CUDA Block 在硬件调度器里工作窃取

CUDA kernel 的 grid 形状通常在 launch 时就确定，但“启动多少个 block”一直存在两种相反的工程取舍：

- **固定每个 block 的工作量**：问题有多少个逻辑任务，就启动多少个 block。硬件调度器可以把后续 block 分给先空闲的 SM，天然适应任务时长差异；低优先级 kernel 的 block 结束后，也能给更高优先级 kernel 腾出调度机会。代价是每个 block 都重复执行 prologue。
- **固定 block 数量**：只启动接近驻留规模的 worker，通过 grid-stride loop 或软件队列处理全部任务。昂贵初始化可以复用，但常驻 worker 可能长期占住 SM；静态映射还会把长尾固化到某些 worker 上。

Blackwell 引入的 **Cluster Launch Control（CLC）** 试图把两者拼在一起：仍然启动覆盖全部逻辑任务的 grid，但允许一个正在运行的 block 或 thread block cluster，异步取消一个**尚未开始执行**的同类工作；取消成功后，硬件返回被取消任务的 CTA 坐标，当前 worker 随即用这个坐标继续计算。

CLC 因而不是普通的全局原子计数器，也不是重新切分 GEMM K 维的 Stream-K。它保留了 CUDA 调度器眼中的逻辑 block 身份，同时让已经付过 prologue 成本的 resident worker“偷走”尚未启动的工作。

![固定工作、固定 worker 与 Blackwell Cluster Launch Control 的调度差异](./pic/blackwell-cluster-launch-control.svg)

*图 1：三种 grid 级工作分配方式。CLC 中，运行中的 CTA 向硬件调度器请求取消一个 pending CTA；成功后取得其 blockIdx，并复用当前 CTA 的 prologue 处理该逻辑任务。本站依据 NVIDIA CUDA Programming Guide 的 CLC 语义与 PTX ISA 说明原创绘制，未复用 NVIDIA 或第三方图形资产。许可：本站原创图，可在保留本文链接和来源说明的前提下引用。机制来源：[CUDA Programming Guide — Work Stealing with Cluster Launch Control](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html)、[PTX ISA — clusterlaunchcontrol.try_cancel](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-try-cancel)。*

## 1. 背景：为什么 persistent worker 仍然会有调度问题

设逻辑任务数为 \(N\)，每个任务的主体时间为 \(t_i\)，所有任务共享一次昂贵的初始化 \(t_{pro}\)。固定工作方案让第 \(i\) 个 block 执行

\[
t_{block,i}=t_{pro}+t_i.
\]

当 \(N\) 远大于可同时驻留的 CTA 数时，硬件会不断把未启动 block 派给空闲 SM。短任务完成得快的 SM 可以多接几个 block，因此负载均衡由硬件自然完成。问题是 \(t_{pro}\) 被执行了 \(N\) 次。卷积系数、描述符推导、查表、随机状态、流水线对象和共享元数据初始化都可能让这部分成本不可忽略。

固定 block 数的 persistent kernel 只让 \(P\) 个 worker 执行 prologue，再循环处理任务：

~~~text
logical = worker_id
while logical < N:
    compute(logical)
    logical += P
~~~

总 prologue 次数从 \(N\) 降到 \(P\)，但代价也很具体：

1. **logical += P** 是静态分配；某些任务更慢时，对应 worker 会形成长尾。
2. 即使用原子计数器改成动态队列，固定数量的 worker 仍可能长时间驻留。
3. 当高优先级 stream 中出现新 kernel 时，常驻 CTA 只有主动退出才会释放调度槽位。
4. 软件队列只保存“任务编号”，硬件调度器已经看不到那些任务原本对应的 pending block。

CLC 的关键变化是：**待偷取任务仍然是硬件调度器尚未启动的 CTA/cluster**。运行中的 worker 不从软件计数器领取任意编号，而是请求调度器取消一个 pending 工作，并返回它的原始坐标。

## 2. 机制：取消的是“尚未启动”，不是抢占正在运行的 CTA

CLC 的基本状态转换可以写成：

\[
\text{pending CTA}
\xrightarrow{\text{successful cancel}}
\text{encoded CTA id}
\xrightarrow{\text{decode}}
\text{current worker's next task}.
\]

这里有三个边界必须先说明。

### 2.1 它不抢占已经运行的 block

**clusterlaunchcontrol.try_cancel** 面向尚未开始执行的 CTA 或 cluster。已经 resident 的 block 不会被中途打断，也不会迁移执行上下文。CLC 的“work stealing”是把 pending work 交给现有 worker，而不是 CPU 意义上的线程抢占。

### 2.2 成功后返回原逻辑坐标

取消结果写入 shared memory 中的编码结果对象。查询指令先判断是否成功；只有成功时，才能解码被取消工作的 **ctaid.x/y/z**。当前 worker 用这个坐标替换自己的逻辑 **blockIdx**，继续执行同一份任务主体。

这使 CLC 很适合“任务由 block 坐标唯一确定”的 grid：原始映射、边界判断和数据地址公式都可以保留，只需把直接读取 **blockIdx** 改为读取循环中的逻辑坐标。

### 2.3 失败是协议终止信号

请求可能因为没有可取消的 index 而失败，也可能因为调度器正在为更高优先级 kernel 创造运行机会而失败。后者非常重要：worker 观察到失败后退出，调度槽位就可以交给高优先级工作；低优先级 grid 中尚未取消的 block 仍可在之后由调度器继续启动。

失败不是“休息一下再重试”。根据 CUDA Programming Guide：

- **观察到一次失败后再次提交取消请求属于 undefined behavior**；
- **从失败结果中读取 CTA index 也属于 undefined behavior**。

因此，**success == false** 必须直接结束 work-stealing loop，不能把它当成普通的空队列轮询。

## 3. 五步协议：request → expect_tx → compute → wait → decode

CLC 请求是 async proxy 操作。它把编码结果写入 shared memory，并通过 **mbarrier** 通知完成。一个 thread-block 版本需要：

- 具有 16-byte 结果布局的 **uint4 result**；
- 一个 64-bit shared-memory **mbarrier**；
- barrier phase/parity；
- 一个当前逻辑 CTA 坐标。

下面是刻意省略模板参数与错误处理的结构化伪代码，API 名称对应 libcu++ PTX wrappers：

~~~cpp
__shared__ uint4 result;
__shared__ uint64_t bar;
int phase = 0;

if (thread_rank == 0)
    ptx::mbarrier_init(&bar, 1);

// 只做一次，可被后续逻辑任务复用
auto reusable = expensive_prologue();

int3 logical_cta = make_int3(blockIdx.x, blockIdx.y, blockIdx.z);

while (true) {
    __syncthreads();  // 首轮保证 barrier 已初始化；后续防止覆盖 result

    if (thread_rank == 0) {
        acquire_async_proxy_before_write();
        cg::invoke_one(cg::coalesced_threads(), [&] {
            ptx::clusterlaunchcontrol_try_cancel(&result, &bar);
        });
        ptx::mbarrier_arrive_expect_tx(
            /* CTA scope, shared space, */ &bar, sizeof(uint4));
    }

    compute_one_logical_task(logical_cta, reusable);

    while (!ptx::mbarrier_try_wait_parity(
               /* acquire, CTA scope, */ &bar, phase)) {}
    phase ^= 1;

    bool success =
        ptx::clusterlaunchcontrol_query_cancel_is_canceled(result);
    if (!success)
        break;

    logical_cta = decode_first_ctaid_xyz(result);
    release_generic_read_to_async_proxy();
}
~~~

这段骨架的时间关系比语法更重要。

### 第一步：request

由一个线程提交 **clusterlaunchcontrol_try_cancel**。该指令是 uniform instruction，官方示例把它放在 **cooperative_groups::invoke_one** 中，使编译器能优化线程选择过程。多线程同时请求并非完全禁止，但会取消多个工作，还要求每个提交线程使用独立 result，并正确调整 barrier arrival/transaction count；通常没有必要承担这组复杂度。

### 第二步：expect_tx

提交线程调用 **mbarrier_arrive_expect_tx(..., sizeof(uint4))**，告诉 barrier 这次异步事务会写入 16 byte 结果。barrier 初始化 arrival count 为 1。

### 第三步：compute

请求发出后，当前 CTA 立即计算 **logical_cta** 对应任务。取消请求与有用计算重叠，这是 CLC 不应被写成“请求—原地忙等—再计算”的原因。理想情况下，硬件请求延迟被当前任务主体完全隐藏。

### 第四步：wait

当前任务完成后，通过 parity-aware **mbarrier_try_wait_parity** 等待异步结果。每次完成后翻转 phase。真实实现还要使用官方示例中的 acquire 语义与正确 scope。

### 第五步：decode

先查询 **is_canceled**。成功才读取 **get_first_ctaid_x/y/z**，并进入下一轮；失败立即退出。下一轮复用同一个 result 前，需要完成 generic proxy 与 async proxy 之间的可见性保护，避免上一轮读取与下一轮异步写发生数据竞争。

## 4. 内存模型：为什么一个 __syncthreads() 不够

CLC 最容易写错的部分不是索引，而是 **async proxy 与 generic proxy 的跨代理可见性**。

普通 CUDA 线程通过 generic proxy 读取 **result**；CLC 硬件操作通过 async proxy 写 **result**。**mbarrier** 负责通知事务完成，但循环还要解决两件事：

1. generic 侧在 decode 前必须看到 async 侧已经完成的写；
2. 下一轮 async 写覆盖 **result** 前，上一轮 generic 读必须已经结束。

CUDA Programming Guide 的示例在请求前使用 acquire 方向的 proxy fence，并在成功 decode 后使用 release 方向的 proxy fence；再配合 CTA 同步、带 acquire 语义的 barrier wait 和 phase 翻转，建立循环迭代之间的正确次序。

工程上不应把这些 fence 当作“可能可以删掉的保守代码”。编译器内存模型和硬件 proxy 是协议的一部分。若需要优化，先用官方模式建立正确版本，再通过 SASS、性能计数器和一致性测试判断开销，而不是从一个在当前样片上“看起来能跑”的弱同步版本开始。

还应确保：

- barrier 初始化对整个 CTA 可见；
- **result** 在请求完成前不被普通线程读取；
- **result** 在所有 decode 完成前不被下一轮覆盖；
- 失败路径不执行 index query；
- 所有线程以一致控制流离开循环，避免部分线程退出、部分线程继续使用 CTA 同步。

## 5. 从 block 扩展到 thread block cluster

对 cluster，取消单位从单个 CTA 变成一个完整 thread block cluster。协议骨架相同，但 scope 与索引恢复方式不同：

1. 由 **一个 cluster thread** 发起 multicast cancel；
2. cluster 内每个 block 的 shared **result** 收到相同编码值；
3. 返回值对应被取消 cluster 中 local block index 为 **{0,0,0}** 的基准 CTA；
4. 每个 block 再加上自己的 **cluster_group::block_index()**，恢复该 block 的实际逻辑 CTA 坐标；
5. 每个 block 使用本地 shared-memory barrier，但 barrier 操作采用 cluster scope；
6. 第一次取消前用 **cluster_group::sync()** 保证 cluster 的所有 block 已经存在。

可把索引恢复写成

\[
\mathbf{cta}_{logical}
=
\mathbf{cta}_{cancelled,base}
+
\mathbf{block}_{local\ in\ cluster}.
\]

cluster 版本的同步错误影响整个 cluster，不适合从 block 版机械替换 API 名称。尤其要检查 cluster 维度、grid 可整除条件、local offset 和 multicast result 的生命周期。

## 6. 与原子队列、Persistent Kernel、Stream-K 的关系

| 方案 | 调度器看到的逻辑工作 | 最小偷取单位 | prologue 复用 | 高优先级工作介入 |
|---|---|---:|---:|---|
| 固定 work/block | 每个任务一个 pending CTA | 无显式偷取 | 否 | block 完成后可调度 |
| 固定 worker + 静态 stride | 只有固定数量 CTA | 软件指定任务 | 是 | worker 退出前可能受阻 |
| 固定 worker + 原子队列 | 只有固定数量 CTA | 队列中的任务 id | 是 | worker 退出前可能受阻 |
| CLC | 每个任务仍对应 pending CTA/cluster | 被取消 CTA/cluster | 是 | 取消失败可促使 worker 退出 |
| Stream-K | GEMM 的 K iterations 被重新分区 | K-iteration 区间 | 通常是 | 取决于 scheduler 实现 |

CLC 与原子队列的核心差别不是“有没有原子指令”，而是任务所有权在哪里。原子队列把全部待办任务放进软件状态，硬件只看见少量 persistent CTA；CLC 的待办任务仍在硬件 grid 中，当前 worker 只能接手被调度器成功取消的 index。

CLC 与 Stream-K 也解决不同问题。Stream-K 把 GEMM 的 K-loop 切成更均匀的迭代区间，可能需要 partial-tile reduction；CLC 不改变一个逻辑 CTA 内部的算法，只动态回收未启动 CTA 的原坐标。两者可以组合：例如 CTA 内使用高度流水化的 GEMM mainloop，grid 级用 CLC 复用昂贵 scheduler/prologue；但组合后的索引、workspace 和退出协议必须一起验证。

## 7. 工程落地流程

### 7.1 先把 kernel 拆成“可复用 prologue + 单任务主体”

CLC 需要当前 CTA 用多个逻辑 **blockIdx** 重复调用任务主体。首先明确哪些状态可以跨任务复用：

- 与逻辑坐标无关的系数、描述符和查表；
- pipeline、barrier 或 shared-memory 布局初始化；
- 与 worker 身份相关、但不与任务 id 绑定的状态。

与逻辑坐标相关的地址、边界、随机序列和输出位置必须在每轮重新计算。若 prologue 隐含缓存了原始 **blockIdx**，复用后很容易写错位置。

### 7.2 保留三个可比较实现

同一算法至少保留：

1. fixed-work baseline；
2. fixed-block/grid-stride baseline；
3. CLC 版本。

这样才能区分收益究竟来自 prologue 复用、静态 worker 数变化，还是 CLC 的动态取消。只拿 CLC 和一个未调优 baseline 比较，无法形成可靠结论。

### 7.3 做编译期与运行时 capability gate

CLC 由 Blackwell、compute capability 10.0 引入。工程实现应同时检查：

- toolkit/libcu++ 是否提供所需 PTX wrappers；
- device code 是否为支持的目标架构编译；
- 运行时设备 capability 是否满足要求；
- 不支持时是否回退到 fixed-work 或普通 persistent kernel。

不要让 fatbin 在旧 GPU 上走进含 CLC 指令的路径，也不要把“编译成功”等同于“部署机器可执行”。

### 7.4 把失败路径当作正常控制流测试

测试不能只覆盖“所有请求都成功直到队列耗尽”。至少要覆盖：

- 任务数接近、略高于和远高于 resident CTA 数；
- 请求第一次就失败；
- 成功若干次后失败；
- 另一个高优先级 stream 中同时提交短 kernel；
- 1D/2D/3D grid 的坐标解码；
- cluster 维度大于 1 的 local offset。

调试版可为每个逻辑任务维护 hit counter：结束后验证每个 index **恰好执行一次**。这比仅比较最终浮点结果更容易发现重复执行或漏算。

## 8. 性能与资源模型

CLC 的收益可以先用总工作量模型判断。设：

- \(N\)：逻辑任务数；
- \(B_{start}\)：实际启动并执行 prologue 的 CTA 数；
- \(S=N-B_{start}\)：成功取消并由已有 worker 接手的任务数；
- \(t_{pro}\)：每个 CTA 的可复用 prologue；
- \(t_i\)：第 \(i\) 个任务主体时间；
- \(t_{ctl}\)：一次 request、barrier、decode 与 fence 的未隐藏成本。

固定工作方案的总工作量近似为

\[
W_{fixed}=N t_{pro}+\sum_{i=1}^{N}t_i.
\]

CLC 近似为

\[
W_{CLC}=B_{start}t_{pro}+\sum_{i=1}^{N}t_i+R t_{ctl},
\]

其中 \(R\) 包含成功请求和每个 worker 最终观察到的失败请求。可节省的总工作上界约为

\[
\Delta W\approx (N-B_{start})t_{pro}-R t_{ctl}.
\]

但 wall time 还取决于并发度与长尾。请求和当前任务可重叠，因此一次请求的暴露延迟更接近

\[
t_{ctl,exposed}
\approx t_{decode+fence}
+\max(0,t_{request}-t_i),
\]

而不是完整请求延迟。任务太短时，barrier wait 会暴露；任务适中且 prologue 昂贵时，CLC 更有机会获益。

### 8.1 有利条件

- prologue 计算明显，且可安全跨多个逻辑任务复用；
- \(N\) 大于有效 resident CTA/cluster 数；
- 任务时间有方差，静态 stride 会形成长尾；
- 需要与高优先级 kernel 共置，希望低优先级 worker 能及时让出槽位；
- 单任务主体足以隐藏异步取消请求；
- CTA 内资源配置仍能维持目标 occupancy。

### 8.2 不利条件

- 单任务非常短，控制协议比有用计算更贵；
- prologue 很轻，几乎没有可摊销部分；
- \(N\) 接近或小于驻留规模，没有足够 pending CTA 可取消；
- kernel 已由寄存器、shared memory 或内存带宽完全限制；
- 大多数请求很快失败，控制开销没有换来 prologue 复用；
- 算法依赖每个物理 CTA 只执行一次的隐含状态。

### 8.3 不要遗漏静态资源成本

CLC 复用的是 prologue 的**执行结果**，不会自动减少每个 resident CTA 在编译期声明的寄存器和 shared-memory 配额。若 reusable 状态本身占用大量寄存器或 shared memory，occupancy 仍可能下降。

建议同时记录：

- kernel duration 与 P50/P95；
- 实际启动/完成的 CTA 数；
- cancellation success/failure 数和成功率；
- 每个 worker 处理的逻辑任务数分布；
- SM active、eligible warps 与 stall reason；
- 寄存器、静态/动态 shared memory 和 occupancy；
- 高优先级干扰 kernel 的响应时间；
- prologue 单独计时或通过对照 kernel 估算的成本。

Nsight Systems 适合观察并发 kernel 与优先级时间线；Nsight Compute 用于判断 CLC 版本是否因资源或控制流改变了 CTA 内效率。两者应与 CUDA Events 的稳定重复计时交叉验证。

## 9. 局限与常见误区

1. **CLC 不是任意任务队列。** 它只能接手自己 grid 中仍未启动、且被硬件成功取消的 CTA/cluster。
2. **CLC 不保证请求成功。** “仍然看起来有任务”也不能成为失败后重试的理由。
3. **失败不能查询 index。** 先 query success，再 decode 坐标。
4. **取消不是运行中抢占。** 已 resident CTA 必须自行推进到退出点。
5. **高优先级响应仍非硬实时。** CLC 改善让出机会，但不提供确定性抢占延迟。
6. **协议有固定成本。** mbarrier、proxy fence、循环与索引解码对细粒度任务可能得不偿失。
7. **共享状态复用可能改变算法语义。** 随机数、归约临时区、任务相关 descriptor 和输出 epilogue 都要重新审计。
8. **cluster 版本不是 block 版的简单放大。** multicast result、cluster scope、local block offset 与全 cluster 存活条件都必须满足。
9. **收益不可跨 kernel 外推。** prologue 比例、任务方差、occupancy 和并发负载共同决定结果。

## 10. 可复现实验设计

构造一个参数化 kernel，把 prologue 成本、任务成本和任务方差分开控制：

- **prologue_cycles**：重复计算或生成可复用系数；
- **task_cycles_mean**：每个逻辑任务的平均主体；
- **task_variance**：由逻辑 id 决定的可复现时长差异；
- **N/P**：逻辑任务数相对有效并发 CTA 数的比例；
- **interference**：是否在高优先级 stream 周期性提交短 kernel。

对 fixed-work、fixed-block static stride、atomic-queue persistent 和 CLC 使用相同 block size、数据路径与数值验证。扫描 \(N/P\)、prologue/主体比例和方差，每个点预热后重复计时，报告中位数与尾延迟。

除总时间外，至少加入两个可解释指标：

\[
r_{cancel}=\frac{\text{successful cancellations}}
{\text{all cancellation requests}},
\]

\[
I_{worker}=
\frac{\max_j n_j}{\frac{1}{P}\sum_j n_j},
\]

其中 \(n_j\) 是 worker \(j\) 完成的逻辑任务数。前者说明 CLC 是否真正复用了 worker，后者帮助判断负载是否集中在少数 CTA。若总时间变快但高优先级 kernel 响应明显恶化，也不能算合格的调度优化。

## 11. 实践检查表

### 正确性

- [ ] 目标设备为 compute capability 10.0 或更高，并有运行时 fallback；
- [ ] prologue 与任务主体已分离，任务相关状态每轮重建；
- [ ] 取消请求只由一个 CTA/cluster thread 提交；
- [ ] **result** 与 **mbarrier** 位于 shared memory，大小、对齐和 transaction bytes 正确；
- [ ] barrier 初始化、arrival count、phase 翻转和 scope 正确；
- [ ] async/generic proxy fence 沿用官方 acquire/release 模式；
- [ ] 只在 success 后解码 CTA index；
- [ ] 观察失败后立即退出，不再次提交请求；
- [ ] 所有线程以一致控制流进入同步点并退出循环；
- [ ] cluster 版已处理 multicast、cluster sync 和 local block offset；
- [ ] hit counter 验证每个逻辑 index 恰好执行一次；
- [ ] 与 fixed-work reference 做数值和边界对照。

### 性能

- [ ] fixed-work、fixed-block 和 CLC 使用相同任务主体；
- [ ] 分别扫描 prologue 成本、任务粒度、任务方差与 \(N/P\)；
- [ ] 记录取消成功率和每 worker 任务数，而不只看 kernel time；
- [ ] 检查寄存器、shared memory 和 occupancy 是否变化；
- [ ] 确认请求延迟能与当前任务重叠；
- [ ] 用高优先级干扰 kernel 验证让出行为与响应时间；
- [ ] 同时查看 Nsight Systems 时间线和 Nsight Compute 指标；
- [ ] 仅在真实 workload 分布上建立 dispatch 阈值。

## 小结

Cluster Launch Control 的价值不在于创造新的任务编号，而在于把“未启动的 CUDA block”本身变成可转移的工作单位。一个已运行 CTA 可以异步请求调度器取消 pending CTA，取得其原始坐标，并在同一 resident worker 中复用昂贵 prologue；当请求失败时，worker 退出，又为更高优先级工作保留了调度机会。

这套机制把固定工作 grid 的硬件可见性，与 persistent loop 的状态复用结合起来，但正确性依赖严格的 **mbarrier**、proxy fence、单线程提交和失败终止协议。性能上也没有免费午餐：只有当 prologue 足够贵、任务足以隐藏请求、pending work 足够多，而且资源占用没有抵消收益时，CLC 才可能优于两个传统基线。

最可靠的落地方法是先保留 fixed-work 与 fixed-block 对照，把每个逻辑 index 的 exactly-once 验证做扎实，再用取消成功率、worker 分布和高优先级响应时间解释性能，而不是把“Blackwell 新指令”直接等同于加速。

## 参考资料

1. NVIDIA. *CUDA Programming Guide — Work Stealing with Cluster Launch Control*. <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html>
2. NVIDIA. *Parallel Thread Execution ISA — clusterlaunchcontrol.try_cancel*. <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-try-cancel>
3. NVIDIA. *libcu++ PTX API*. <https://nvidia.github.io/cccl/unstable/libcudacxx/ptx_api.html>
4. NVIDIA. *Blackwell Tuning Guide*. <https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html>
5. NVIDIA. *CUDA Programming Guide — Async Thread and Async Proxy*. <https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html#advanced-kernels-hardware-implementation-asynchronous-execution-features-async-thread-proxy>
