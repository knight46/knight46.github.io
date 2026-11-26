---
title: CUPTI Range Profiling：从指标调度、Replay 到可复现的 CUDA 性能测量
date: 2026-11-27
category: CUDA
summary: 系统拆解 CUPTI Range Profiling 的指标枚举与调度、Config/Counter Data Image、Auto/User Range、三种 Replay 模式，以及控制测量开销和复现误差的工程方法。
tags: CUDA, CUPTI, Range Profiling, Nsight Compute, GPU Performance, Replay
---

# CUPTI Range Profiling：从指标调度、Replay 到可复现的 CUDA 性能测量

GPU 性能计数器不是一组可以随时读取的普通寄存器。一个看似简单的“DRAM 利用率”或“Tensor Core 吞吐率”，可能由多个原始计数器组合而成；这些计数器又受硬件采集槽位、计数域和复用约束，未必能在一次执行中同时取得。采集工具因此必须先把指标编译成调度配置，再让同一段工作负载执行一个或多个 pass，最后把原始数据解码并求值。

这正是 CUPTI Range Profiling 解决的问题。CUDA 12.6 Update 2 引入的 `cuptiRangeProfiler*` 高层 Target API，与 CUDA 12.6 GA 提供的 Profiler Host API 配合，把流程分成“Host 规划指标—Target 采集 range—Host 评价结果”三部分。它适合嵌入性能回归、自动调优器、领域应用测试框架和自定义观测工具，但也把 replay、状态恢复和实验控制的责任明确暴露给工具开发者。

![CUPTI Range Profiling 数据流与 Replay 回路](./pic/cupti-range-profiling-workflow.svg)

*图源与许可：本站原创，许可随本文使用；未复用或描摹 NVIDIA 图像。流程依据 NVIDIA CUPTI 文档中的 [Profiler Host API](https://docs.nvidia.com/cupti/main/main.html#cupti-profiler-host-api)、[Range Profiling API Usage](https://docs.nvidia.com/cupti/main/main.html#cupti-range-profiling-api) 与两组 API Reference 整理。*

## 1. 背景：为什么采一个指标也可能需要 Replay

CUPTI 指标可以粗略看成三层：

1. **硬件原始事件**：由 GPU performance monitor 计数，例如某个单元的 active cycle 或事务数；
2. **基础指标与 rollup**：对事件按 `sum`、`avg`、`min`、`max` 等方式聚合；
3. **派生 submetric**：把一个或多个基础量归一化为 `per_second`、`pct_of_peak_sustained_elapsed` 等结果。

因此，指标名的后缀不是显示格式，而是语义的一部分。同一个 base metric 的 `.sum` 与 `.avg` 不可互换，百分比也必须说明相对于哪个 peak、在哪个时间域上计算。工具不应把自己熟悉的指标字符串硬编码为所有 GPU 都支持的集合，而应按目标 chip 枚举并校验。

当请求的原始事件不能同时驻留在硬件计数槽位时，Profiler Host 会把它们调度成多个 pass。每个 pass 只采可共存的一组事件，最终结果再按同一个 range 合并。由此产生两个直接结论：

- **指标越多，测量不一定越完整，反而可能让 pass 数、回放时间和扰动一起上升；**
- **多个 pass 必须观察逻辑上相同的工作负载，否则合并出来的派生指标没有一致实验对象。**

静态 launch 属性、occupancy 上限或 device 属性通常不需要这种硬件 replay；SASS patching、source-level attribution 等软件插桩指标还可能有另一套开销。设计采集方案时应先区分数据来源，再判断是否值得放入同一个实验。

## 2. 机制：Host 端三阶段——枚举、配置与求值

Profiler Host API 可以在没有运行目标 workload 的情况下按 chip 工作。工程上最好把它拆成三个明确阶段。

### 2.1 Enumeration：先确认名字和语义

`cuptiProfilerHostInitialize` 创建 host object。随后使用 `cuptiProfilerHostGetBaseMetrics`、`cuptiProfilerHostGetSubMetrics` 和 `cuptiProfilerHostGetMetricProperties` 枚举目标芯片支持的指标、submetric 与属性。

这一阶段应完成：

- 记录 chip 名称和 CUPTI 版本；
- 将用户输入解析为完整 metric name，而不是只存一个模糊别名；
- 拒绝当前 chip 不支持的指标；
- 在输出 schema 中保留 rollup、submetric、collection scope 和单位。

指标目录适合按“性能问题”组织，例如计算吞吐、DRAM/L2、scheduler、instruction mix，而不是直接暴露一个巨大的平铺列表。这样上层策略可以先问“是否受内存带宽限制”，再选择最小证据集。

### 2.2 Configuration：把指标集合编译为 Config Image

`cuptiProfilerHostConfigAddMetrics` 把所选指标加入 host object，随后通过 `cuptiProfilerHostGetConfigImageSize` 与 `cuptiProfilerHostGetConfigImage` 生成 Config Image。它保存的是**采什么以及如何调度**，不是测量值。

在正式运行前调用 `cuptiProfilerHostGetNumOfPasses`，可以得到当前配置需要的 pass 数。这个数字应成为采集计划的硬门槛：

- pass 数超出预算时，先拆分问题或缩减指标；
- 对回归测试，固定指标集合并记录其 Config Image 哈希；
- 更换 GPU chip 或 CUPTI 版本后重新生成，不把旧 image 当成可移植格式；
- 不把“一次 API 调用”误认为“一次 workload 执行”。

### 2.3 Evaluation：按 Range Index 求最终值

Target 完成采集和 decode 后，Counter Data Image 才包含可供 host 读取的 range 数据。工具先获得有效 range 数及名称，再对每个 range index 调用 `cuptiProfilerHostEvaluateToGpuValues`。结果应与 range name、metric name、单位、pass 数和运行元数据一起落盘。

Config Image 和 Counter Data Image 的职责必须分清：

| 对象 | 生成位置 | 保存内容 | 典型生命周期 |
| --- | --- | --- | --- |
| Config Image | Host configuration | 指标依赖与硬件调度配置 | 同 chip、同配置可复用 |
| Counter Data Image | Target collection/decode | 各 range 的采集数据 | 每次受控测量生成 |

Counter Data Image 不是“已经排好表的最终指标”。缺少 Host evaluation、range 映射和指标后缀时，仅保存这个二进制对象并不足以复现实验结论。

## 3. 工程流程：围绕 CUDA Context 管理 Target 生命周期

Range Profiler 工作在 CUDA context 级。一个稳妥的调用顺序是：

1. 创建并确认待测 CUDA context；
2. `cuptiRangeProfilerEnable` 创建 range profiler object；
3. `cuptiRangeProfilerGetCounterDataSize` 查询容量；
4. 分配 buffer，并用 `cuptiRangeProfilerCounterDataImageInitialize` 初始化；
5. `cuptiRangeProfilerSetConfig` 传入 Config Image、Counter Data Image、range/replay mode、最大 range 数和 nesting 参数；
6. `cuptiRangeProfilerStart` 开始本 pass；
7. 执行 Auto Range workload，或用 `cuptiRangeProfilerPushRange` / `cuptiRangeProfilerPopRange` 包围 User Range；
8. `cuptiRangeProfilerStop` 结束本 pass，并检查是否已提交全部 pass；
9. 按 replay 模式恢复状态并重复，直到完成；
10. `cuptiRangeProfilerDecodeData` 把硬件采集内容写入 Counter Data Image；
11. 查询实际 range 数、丢失情况与名称，最后 `cuptiRangeProfilerDisable`。

所有参数结构都应零初始化并填写对应的 `structSize`。每个 CUPTI/CUDA 返回值都要检查；`PushRange` 与 `PopRange` 必须严格配对。工具还应把“配置允许的最大 range 数”和“Counter Data Image 实际容纳的 range 数”分开校验，否则 decode 可能报告 dropped ranges。

容量规划至少涉及：

- 每 pass 最大 range 数；
- User Range 的最大嵌套深度；
- metric 数和 image size；
- replay 保存 context/device state 所需空间；
- 同一进程里并行存在的 context 数。

不要在数据采完后才发现 buffer 太小。对动态 workload，可以先运行一次不采计数器的 discovery pass，确定稳定的 range 命名和上界，再进入正式测量。

## 4. Auto Range 与 User Range：边界本身会改变实验

### 4.1 Auto Range：每次 Kernel Launch 一个 Range

Auto Range 省去显式标注，并天然提供 kernel 粒度结果。但官方文档明确指出：它在每个 kernel 边界执行 context synchronization，使操作同步化。原本跨 stream 并发的 kernel 可能被串行化；如果两个 launch 之间存在依赖于异步进展的协议，甚至可能进入挂起状态。

因此 Auto Range 适合：

- 独立、可重复的 kernel microbenchmark；
- 已确认没有跨 kernel 异步依赖的短序列；
- 需要逐 kernel 指标，并接受同步扰动的诊断。

它不等于“无侵入地观察原始并发时间线”。若问题本身是 overlap、stream 并发或 producer-consumer 协作，应先用 Activity/trace 工具确认时序，再决定计数器实验如何划界。

### 4.2 User Range：显式包围一个逻辑阶段

User Range 允许一个 range 覆盖多个异步 kernel，也允许嵌套。它更适合一个迭代、一个 solver phase、一次 attention block 或一段稳定的 CUDA Graph 执行。

代价是结果归因变宽：某个 range 的 DRAM 字节数表示整个区间的总量，不能天然归到其中某个 kernel。range 越宽，运行时间越长，回放和状态恢复成本越高，也越容易混入 CPU 调度、数据输入或其他 context 的变化。

好的 range 应满足三个条件：

1. 对应一个可以用一句话描述的性能问题；
2. 输入和设备状态可在每个 pass 前恢复；
3. 内部 kernel 序列和 range stack 可稳定重现。

## 5. 三种 Replay：谁负责重复，谁就负责一致性

| Replay 模式 | 支持的 Range | 谁重复工作 | 状态责任 | 适用场景 |
| --- | --- | --- | --- | --- |
| Kernel Replay | 仅 Auto | CUPTI 重放 kernel | CUPTI 保存/恢复必要状态 | 独立 kernel、最小工具代码 |
| User Replay | Auto / User | 应用重复 Start/Stop 内工作 | 应用或 Checkpoint API 恢复状态 | 复合阶段、自定义控制 |
| Application Replay | Auto / User | 外层控制器重启整个进程 | 进程初始化重建；中间 counter data 延续 | 设备内保存压力大、可确定重启 |

### 5.1 Kernel Replay

CUPTI 自动保存和恢复状态并多次执行 kernel。它使用简单，但只支持 Auto Range，而且保存被 kernel 修改的状态可能占用显存、主机内存乃至文件系统资源。kernel 有大范围写入或依赖外部时序时，不能只因为接口代办了 replay 就假定测量便宜。

### 5.2 User Replay

应用重复执行被测工作，并在每个 pass 前恢复输入、输出 buffer、随机数状态、allocator 状态及其他会影响控制流的数据。CUPTI Checkpoint API 可以辅助保存和恢复常见 device functional state，但工具仍需审查未覆盖的主机状态、I/O 和外部副作用。

一个安全的控制框架是：

    prepare_fixed_input();
    save_replay_state();

    do {
        restore_replay_state();
        start_range_profiler();
        run_measured_region();
        stop_range_profiler(&all_passes_submitted);
    } while (!all_passes_submitted);

    decode_counter_data();

这里省略了错误处理和具体参数，只表达所有权：恢复发生在每次 replay 之前，是否完成由 Stop 返回的状态决定，不能写死循环次数。

### 5.3 Application Replay

Application Replay 用多次进程启动换取更低的设备内状态保存压力。每次运行必须使用同一个 Config Image，并正确传递中间 Counter Data；下一次配置还要使用上一轮报告的 pass index 与目标 nesting level。

它要求比“输入文件相同”更强的确定性：

- 使用同一 GPU 与相容的软件栈；
- kernel 序列、stream 关系和 range stack 一致；
- 动态 shape、JIT、autotuning 与随机分支稳定；
- range 命名不能依赖地址、PID 或非确定时间戳；
- 失败重试不能把旧 run 的 counter data 混入新 run。

外层控制器应给一次逻辑测量分配唯一 run ID，并校验配置哈希、设备 UUID、range 序列摘要和 pass index 后再合并。

## 6. 性能与资源模型：先预算 Pass，再预算扰动

一次 Range Profiling 的墙钟成本可以粗略写成：

    T_profile ≈ T_init
              + P × T_range
              + Σ T_save_restore(pass)
              + T_decode
              + T_evaluate

其中 `P` 是调度后的 pass 数。这个模型还没有包括 Auto Range 同步导致的并发损失、cache 冷热变化和频率波动。对短 kernel，初始化、同步和保存状态可能占主导；对长 range，`P × T_range` 更重要；对写入状态很大的 kernel，save/restore 的空间和传输成本可能成为瓶颈。

资源侧至少记录：

- Config Image 与 Counter Data Image 字节数；
- pass 数、range 数、dropped range 数；
- checkpoint 使用的 device/host/file 空间；
- profiler 前后的 GPU memory headroom；
- 每次 pass 的墙钟时间，而不只记录最终 metric。

指标选择应采用逐层收敛：

1. 用少量吞吐指标判断 compute、memory 或 latency 方向；
2. 只对可疑子系统增加 L2、DRAM、scheduler 或 instruction 指标；
3. 若新增指标显著增加 pass，拆成独立实验；
4. 只有在回归测试确实需要时，才保留长期固定的指标集。

“一次采 full set”通常不是严谨，而是把多个问题和多种扰动混在一起。

## 7. 可复现性：Cache、Clock 与状态必须写进实验协议

多 pass 测量最隐蔽的问题是：第二次执行天然继承第一次留下的状态。L2 hit rate、DRAM 流量、page residency、JIT cache、allocator 和功耗状态都可能变化。

### 7.1 Cache 策略必须与问题一致

如果目标是比较不同 pass 对同一冷启动 workload 的计数器，应在每个 pass 前重置支持的 cache 状态。CUDA 13.4 起，Range Profiler 的 enable 参数提供 cache-control mode，目前文档说明支持 L2 状态；零初始化结构的默认值是 `CUPTI_CACHE_CONTROL_MODE_NONE`。旧版本不能假定该字段存在，必须按编译期和运行期版本分支。

如果目标是稳态服务或训练迭代，则保留 warm cache 可能更符合真实场景。此时应先固定预热次数，再开始所有 profiling pass，并说明“测的是 warm-state”。重置 cache 与保留 cache 没有绝对优劣，错误的是不声明策略。

### 7.2 Clock 与环境

GPU Boost、功耗上限、温度和同卡竞争会改变频率。工具应记录实际 clock/power/temperature，并在有权限且平台支持时使用 CUPTI Clock Control API 或平台管理接口固定策略。不要把某个新版本字段反向描述为 CUDA 12.6 Update 2 的普遍能力；运行时必须报告实际 CUPTI、driver、GPU 和所启用的控制项。

### 7.3 工作负载状态

每次 pass 固定：

- 输入数据、shape、batch size 和随机种子；
- 预热次数、同步点和 range 边界；
- stream 拓扑、CUDA Graph 实例和 kernel 序列；
- GPU 型号、device UUID、driver、CUDA/CUPTI 版本；
- application commit、编译器、编译 flags 和关键环境变量；
- MPS/MIG/Green Context、功耗与时钟配置；
- 同机其他负载和 CPU affinity。

对噪声敏感指标，应重复整组多 pass 实验，而不是把一次逻辑测量内部的不同 pass 当成独立样本。统计分布应基于完整 run。

## 8. 从 Nsight Compute 快速诊断到自定义 CUPTI

自定义 CUPTI 工具的第一步通常不是写代码，而是用 Nsight Compute 验证问题是否值得长期纳入工程流程。

推荐流程：

1. 用 `ncu --list-sets`、`--list-sections` 或 `--query-metrics` 确认当前 GPU 的可用集合；
2. 从 basic set 或少量精确 metric 开始，用 kernel/range 过滤缩小采集边界；
3. 观察 replay pass、profiling overhead 和同步后语义是否仍能回答问题；
4. 固化最小指标集、range 命名和复现协议；
5. 只有在需要批量回归、在线调度集成或自定义数据管线时，再实现 CUPTI Host/Target 生命周期。

Nsight Compute 和 CUPTI 使用同类底层计数机制，但角色不同：前者提供成熟的交互分析、section 和规则系统；后者提供可编程嵌入能力。自定义工具不应复制整个 GUI，而应把已经验证的窄问题稳定地纳入工程流程。

## 9. 局限与常见误区

- **计数器测量会扰动程序**：Auto Range 同步、replay 和状态保存都可能改变时间行为；
- **并非所有指标可同时采集**：同名指标在不同架构上的支持与调度也可能不同；
- **User Range 结果是区间聚合**：不能无依据地归因给某一个 kernel；
- **Kernel Replay 不是零成本**：写入状态越大，保存/恢复越重；
- **Application Replay 依赖确定性**：kernel/range 序列变化会造成错误合并；
- **Counter Data 不是最终报告**：仍需 decode、range 映射和 host evaluation；
- **新版本能力不能默认存在**：例如 Range Profiler cache control 从 CUDA 13.4 起提供；
- **权限和部署会限制采集**：生产节点可能禁用非管理员 performance counter 访问；
- **计数器不解释因果**：高 DRAM 吞吐不自动等于“受带宽限制”，必须结合时间、峰值比例和代码路径。

## 10. 实践检查表

### 配置前

- [ ] 明确一个性能问题和最窄可解释 range；
- [ ] 按 chip 枚举指标，保存完整名称、suffix、单位和 scope；
- [ ] 用 `GetNumOfPasses` 检查 pass 数是否在预算内；
- [ ] 记录 Config Image 哈希、CUPTI/driver/GPU 信息；
- [ ] 选择 Auto/User Range，并确认同步语义可接受。

### Replay 前

- [ ] 选择 Kernel/User/Application Replay；
- [ ] 列出每个 pass 前必须恢复的 device 与 host 状态；
- [ ] 固定输入、随机种子、stream/range 序列和预热策略；
- [ ] 明确 cold-cache 或 warm-cache 目标；
- [ ] 规划 counter/checkpoint buffer 容量和失败清理路径。

### 采集后

- [ ] 检查 `allPassSubmitted`、range 数与 dropped ranges；
- [ ] Decode 后按 range index 求值，不直接解释二进制 image；
- [ ] 同时保存 pass 时间、profiling overhead 和资源占用；
- [ ] 输出 metric 名称、单位、range、配置和环境元数据；
- [ ] 用完整多-pass run 做重复实验和统计比较。

## 小结

CUPTI Range Profiling 的核心不是“读取计数器”，而是管理一次受控实验：Host 端枚举指标并把依赖调度成 Config Image，Target 端围绕 CUDA context 执行一个或多个 replay pass，Counter Data decode 后再按 range 求值。range 边界决定结果语义，replay 模式决定状态责任，cache、clock 和 workload 确定性决定数据是否可比较。

实践中最有效的策略不是追求一次采全，而是先提出窄问题，用最小指标集和最窄 range 获得证据，再逐层补充。只有同时报告指标、pass、开销和实验条件，硬件计数器才会从“看起来精确的数字”变成可解释、可复现的性能结论。

## 参考资料

- NVIDIA. CUPTI Documentation — Profiler Host API. <https://docs.nvidia.com/cupti/main/main.html#cupti-profiler-host-api>
- NVIDIA. CUPTI Documentation — Range Profiling API Usage. <https://docs.nvidia.com/cupti/main/main.html#cupti-range-profiling-api>
- NVIDIA. CUPTI API Reference — Range Profiling API. <https://docs.nvidia.com/cupti/api/group__CUPTI__RANGE__PROFILER__API.html>
- NVIDIA. CUPTI API Reference — Profiler Host API. <https://docs.nvidia.com/cupti/api/group__CUPTI__PROFILER__HOST__API.html>
- NVIDIA. Nsight Compute Profiling Guide — Metric Collection, Replay, Overhead and Reproducibility. <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html>
- NVIDIA. Nsight Compute CLI Guide. <https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html>
- NVIDIA. CUPTI Release Notes. <https://docs.nvidia.com/cupti/release-notes/release-notes.html>
