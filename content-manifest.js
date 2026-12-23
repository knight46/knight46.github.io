window.CONTENT_MANIFEST = {
    "generatedAt": "2026-12-23T23:21:26.580Z",
    "blogs": [
        {
            "slug": "PagedAttention KV Block Tables",
            "title": "PagedAttention：从 KV Block Table 到现代 vLLM Attention Backend",
            "date": "2026-12-24",
            "category": "深度学习系统",
            "summary": "从三层地址空间、块生命周期与一次 decode step 出发，拆解 PagedAttention 如何连接调度器、KV-cache manager、block table 和可替换的 attention backend，并给出性能模型与实现检查表。",
            "tags": [
                "LLM Serving",
                "PagedAttention",
                "KV Cache",
                "vLLM",
                "GPU Memory",
                "CUDA"
            ],
            "coverImage": "blogs/PagedAttention%20KV%20Block%20Tables/pic/pagedattention-address-translation.svg",
            "coverInBody": true,
            "readingMinutes": 12,
            "content": "blogs/PagedAttention%20KV%20Block%20Tables/content.js?v=bb9472b240"
        },
        {
            "slug": "Hopper DPX Dynamic Programming",
            "title": "Hopper DPX 指令：把动态规划的 Min/Max 递推压进 CUDA 融合操作",
            "date": "2026-12-21",
            "category": "CUDA 高性能计算",
            "summary": "从 Smith-Waterman 的 H/E/F 递推与反对角线 wavefront 出发，解释 Hopper DPX 如何融合 add+min/max、三路 min/max 和 ReLU，并给出 CUDA 映射、性能资源模型、跨架构回退及验证清单。",
            "tags": [
                "CUDA",
                "Hopper",
                "DPX",
                "Dynamic Programming",
                "Smith-Waterman",
                "Scientific Computing"
            ],
            "coverImage": "blogs/Hopper%20DPX%20Dynamic%20Programming/pic/dpx-smith-waterman-wavefront.svg",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/Hopper%20DPX%20Dynamic%20Programming/content.js?v=fa9347b213"
        },
        {
            "slug": "NCCL NVLS NVLink SHARP",
            "title": "NVLink SHARP 与 NCCL NVLS：把节点内 AllReduce 的规约搬进 NVSwitch",
            "date": "2026-12-11",
            "category": "HPC",
            "summary": "从 CUDA multicast object、PTX multimem 指令、NVSwitch SHARP 与 NCCL NVLS transport 的联合数据路径出发，解释 NVLS 如何减少节点内 AllReduce 的重复搬运，并给出性能模型、验证流程与故障检查表。",
            "tags": [
                "HPC",
                "GPU Communication",
                "NCCL",
                "NVLink",
                "NVSwitch",
                "AllReduce",
                "Distributed Training"
            ],
            "coverImage": "blogs/NCCL%20NVLS%20NVLink%20SHARP/pic/ring-vs-nvls-dataflow.svg",
            "coverInBody": true,
            "readingMinutes": 10,
            "content": "blogs/NCCL%20NVLS%20NVLink%20SHARP/content.js?v=900b8f760d"
        },
        {
            "slug": "CUDA Memory Synchronization Domains",
            "title": "CUDA Memory Synchronization Domains：隔离通信流量，缩短 Hopper 上的 Fence 等待",
            "date": "2026-12-07",
            "category": "CUDA 高性能计算",
            "summary": "从 fence cumulativity 与 interference 出发，解释 Hopper Memory Synchronization Domains 的语义、逻辑域到物理域的映射、CUDA Runtime 与 NCCL 2.16+ 的用法，并给出性能模型、实验流程和正确性检查表。",
            "tags": [
                "CUDA",
                "Hopper",
                "Memory Model",
                "NCCL",
                "HPC"
            ],
            "coverImage": "blogs/CUDA%20Memory%20Synchronization%20Domains/pic/mem-sync-domain-fence-interference.svg",
            "coverInBody": true,
            "readingMinutes": 13,
            "content": "blogs/CUDA%20Memory%20Synchronization%20Domains/content.js?v=e5ae9ca0bc"
        },
        {
            "slug": "Blackwell Cluster Launch Control",
            "title": "Blackwell Cluster Launch Control：让 CUDA Block 在硬件调度器里工作窃取",
            "date": "2026-12-05",
            "category": "CUDA 高性能计算",
            "summary": "系统解释 Blackwell Cluster Launch Control 如何取消尚未启动的 CTA/cluster、返回被取消的 blockIdx，并用 mbarrier 与 async proxy fence 构建可抢占的持久化工作循环；同时给出性能模型、实现流程与验证清单。",
            "tags": [
                "CUDA",
                "Blackwell",
                "Cluster Launch Control",
                "Work Stealing",
                "Persistent Kernel",
                "GPU Scheduling"
            ],
            "coverImage": "blogs/Blackwell%20Cluster%20Launch%20Control/pic/blackwell-cluster-launch-control.svg",
            "coverInBody": true,
            "readingMinutes": 16,
            "content": "blogs/Blackwell%20Cluster%20Launch%20Control/content.js?v=b4279a4945"
        },
        {
            "slug": "CUDA Stream Ordered Memory Allocator",
            "title": "CUDA Stream-Ordered Memory Allocator：把显存生命周期放回 Stream 时间线",
            "date": "2026-11-30",
            "category": "CUDA",
            "summary": "从 happens-before、memory pool 复用与回收策略出发，系统解释 cudaMallocAsync/cudaFreeAsync 的正确性边界、性能模型、多 Stream、多 GPU 与 IPC 工程方法。",
            "tags": [
                "CUDA",
                "cudaMallocAsync",
                "Memory Pool",
                "GPU Memory",
                "Performance"
            ],
            "coverImage": "blogs/CUDA%20Stream%20Ordered%20Memory%20Allocator/pic/stream-ordered-allocator-timeline.svg",
            "coverInBody": true,
            "readingMinutes": 10,
            "content": "blogs/CUDA%20Stream%20Ordered%20Memory%20Allocator/content.js?v=36174086ee"
        },
        {
            "slug": "CUPTI Range Profiling",
            "title": "CUPTI Range Profiling：从指标调度、Replay 到可复现的 CUDA 性能测量",
            "date": "2026-11-27",
            "category": "CUDA",
            "summary": "系统拆解 CUPTI Range Profiling 的指标枚举与调度、Config/Counter Data Image、Auto/User Range、三种 Replay 模式，以及控制测量开销和复现误差的工程方法。",
            "tags": [
                "CUDA",
                "CUPTI",
                "Range Profiling",
                "Nsight Compute",
                "GPU Performance",
                "Replay"
            ],
            "coverImage": "blogs/CUPTI%20Range%20Profiling/pic/cupti-range-profiling-workflow.svg",
            "coverInBody": true,
            "readingMinutes": 13,
            "content": "blogs/CUPTI%20Range%20Profiling/content.js?v=b3a3b62730"
        },
        {
            "slug": "GPUDirect RDMA DMA BUF",
            "title": "GPUDirect RDMA 与 DMA-BUF：GPU 显存如何绕过 CPU 直达网卡",
            "date": "2026-11-23",
            "category": "HPC / GPU 网络",
            "summary": "从数据面、注册控制面、DMA-BUF 生命周期、PCIe 拓扑与同步语义出发，解释 GPUDirect RDMA 如何让网卡直接 DMA GPU 显存，并给出 NCCL、UCX 与 CUDA-aware MPI 的验证和调优流程。",
            "tags": [
                "HPC",
                "CUDA",
                "GPUDirect RDMA",
                "DMA-BUF",
                "RDMA",
                "NCCL",
                "UCX",
                "GPU Networking"
            ],
            "coverImage": "blogs/GPUDirect%20RDMA%20DMA%20BUF/pic/gpudirect-rdma-dmabuf-stack.svg",
            "coverInBody": true,
            "readingMinutes": 13,
            "content": "blogs/GPUDirect%20RDMA%20DMA%20BUF/content.js?v=81f0283f59"
        },
        {
            "slug": "SET CUDA Graph Pipeline Scheduling",
            "title": "SET：用 Stream-Event 触发调度填平 CUDA Graph 的 Kernel Gap",
            "date": "2026-11-20",
            "category": "CUDA 高性能计算",
            "summary": "从 CUDA Graph 仍然存在的批内/批间空隙出发，解析 SET 如何用独立 stream、预实例化 graph、per-worker queue、完成回调与 work stealing 构造有界流水线，并给出资源模型、落地步骤和正确性检查表。",
            "tags": [
                "CUDA",
                "CUDA Graph",
                "GPU Runtime",
                "Stream",
                "Event",
                "Task Scheduling",
                "HPC"
            ],
            "coverImage": "blogs/SET%20CUDA%20Graph%20Pipeline%20Scheduling/pic/set-bottleneck-annotated.png",
            "coverInBody": true,
            "readingMinutes": 12,
            "content": "blogs/SET%20CUDA%20Graph%20Pipeline%20Scheduling/content.js?v=8f315cb27b"
        },
        {
            "slug": "CUDA L2 Persistence Access Policy Window",
            "title": "CUDA L2 持久化缓存：用 Access Policy Window 管住热点数据",
            "date": "2026-11-16",
            "category": "CUDA 高性能计算",
            "summary": "从 L2 set-aside、Access Policy Window 与 hitRatio 的真实语义出发，给出 CUDA 热点数据持久化缓存的配置流程、并发容量模型、复位方法与可复现实验清单。",
            "tags": [
                "CUDA",
                "L2 Cache",
                "Access Policy Window",
                "GPU Memory",
                "Performance",
                "HPC"
            ],
            "coverImage": "blogs/CUDA%20L2%20Persistence%20Access%20Policy%20Window/pic/cuda-l2-access-policy-window.svg",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/CUDA%20L2%20Persistence%20Access%20Policy%20Window/content.js?v=3c5adc88c1"
        },
        {
            "slug": "CUDA VMM Expandable Segments",
            "title": "CUDA VMM 与 PyTorch Expandable Segments：把显存碎片从物理分配改成虚拟映射问题",
            "date": "2026-11-13",
            "category": "CUDA",
            "summary": "从 CUDA Driver API 的虚拟内存管理出发，拆解 PyTorch expandable_segments 如何将地址预留、物理页分配与映射解耦，并给出动态 batch 场景的诊断、压测、资源模型和使用边界。",
            "tags": [
                "CUDA",
                "PyTorch",
                "GPU Memory",
                "VMM",
                "Deep Learning Systems"
            ],
            "coverImage": "blogs/CUDA%20VMM%20Expandable%20Segments/pic/cuda-vmm-expandable-segments.svg",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/CUDA%20VMM%20Expandable%20Segments/content.js?v=6506eca46f"
        },
        {
            "slug": "GPUDirect Storage cuFile",
            "title": "GPUDirect Storage 与 cuFile：让 GPU 绕过 CPU Bounce Buffer 直连存储",
            "date": "2026-11-09",
            "category": "HPC / CUDA 系统",
            "summary": "从数据路径、cuFile 编程模型、同步与异步 API、compatibility fallback、PCIe 拓扑和请求并发出发，系统梳理 GPUDirect Storage 的机制与可验证的工程落地流程。",
            "tags": [
                "CUDA",
                "GPUDirect Storage",
                "cuFile",
                "GPU I/O",
                "NVMe",
                "HPC"
            ],
            "coverImage": "blogs/GPUDirect%20Storage%20cuFile/pic/gds-data-path.svg",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/GPUDirect%20Storage%20cuFile/content.js?v=01341fb413"
        },
        {
            "slug": "Hopper Warp Specialization",
            "title": "Hopper Warp Specialization：用 TMA、mbarrier 与寄存器再分配拆开搬运和计算",
            "date": "2026-11-06",
            "category": "CUDA 高性能计算",
            "summary": "从 Hopper 的 TMA、WGMMA、mbarrier 和 warp-group 寄存器再分配出发，拆解 producer-consumer mainloop、环形缓冲所有权、CUTLASS 调度、性能资源模型与落地检查方法。",
            "tags": [
                "CUDA",
                "Hopper",
                "Warp Specialization",
                "TMA",
                "WGMMA",
                "mbarrier",
                "CUTLASS",
                "Triton"
            ],
            "coverImage": "blogs/Hopper%20Warp%20Specialization/pic/warp-specialization-overview.svg",
            "coverInBody": true,
            "readingMinutes": 10,
            "content": "blogs/Hopper%20Warp%20Specialization/content.js?v=7e39686a27"
        },
        {
            "slug": "NVFP4 LLM Pretraining",
            "title": "NVFP4 大模型预训练：4-bit 格式、数值稳定性与 Blackwell 实现",
            "date": "2026-11-02",
            "category": "深度学习系统",
            "summary": "从 NVFP4 的 E2M1 数据、16 元素微块与两级缩放出发，分析 RHT、二维量化、随机舍入和高精度回退如何支撑长程 LLM 预训练，并给出 Blackwell 与 Transformer Engine 的落地、性能建模和验证清单。",
            "tags": [
                "NVFP4",
                "FP4",
                "LLM Training",
                "Blackwell",
                "Transformer Engine",
                "Quantization",
                "GPU Systems"
            ],
            "coverImage": "blogs/NVFP4%20LLM%20Pretraining/pic/nvfp4-format-comparison.svg",
            "coverInBody": true,
            "readingMinutes": 8,
            "content": "blogs/NVFP4%20LLM%20Pretraining/content.js?v=cccb5d2d93"
        },
        {
            "slug": "CuTe DSL Layout Algebra",
            "title": "CuTe DSL：用布局代数把 Python 写成硬件级 CUDA Kernel",
            "date": "2026-10-30",
            "category": "CUDA 高性能计算",
            "summary": "从 JIT 执行边界、CuTe layout algebra、TiledCopy/TiledMMA 到双缓冲 GEMM mainloop，解释 CuTe DSL 如何在 Python 元编程体验下保留 CUDA 硬件映射能力，并给出性能建模、验证与选型方法。",
            "tags": [
                "CUDA",
                "CuTe DSL",
                "CUTLASS",
                "Layout Algebra",
                "Tensor Core",
                "GPU Kernel"
            ],
            "coverImage": "blogs/CuTe%20DSL%20Layout%20Algebra/pic/cute-dsl-hardware-mapping.svg",
            "coverInBody": true,
            "readingMinutes": 12,
            "content": "blogs/CuTe%20DSL%20Layout%20Algebra/content.js?v=ad62105089"
        },
        {
            "slug": "CUDA Graph Conditional Nodes",
            "title": "CUDA Graph 条件节点：把动态控制流留在 GPU 上",
            "date": "2026-10-26",
            "category": "CUDA 高性能计算",
            "summary": "从 IF/ELSE、WHILE、SWITCH 的精确语义出发，解释 CUDA Graph Conditional Node 如何让 GPU 依据设备侧数据选择预构建路径，并给出构图、正确性、性能建模与基准测试方法。",
            "tags": [
                "CUDA",
                "CUDA Graphs",
                "Conditional Nodes",
                "GPU Control Flow",
                "HPC",
                "Performance"
            ],
            "coverImage": "blogs/CUDA%20Graph%20Conditional%20Nodes/pic/cuda-graph-conditional-semantics.svg",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/CUDA%20Graph%20Conditional%20Nodes/content.js?v=8626ee3ae5"
        },
        {
            "slug": "CUDA Atomic Memory Model",
            "title": "CUDA 原子内存模型：Scope、Order 与 Fence 如何组合",
            "date": "2026-10-23",
            "category": "CUDA 高性能计算",
            "summary": "从原子性、内存顺序与线程作用域三个正交维度出发，用 happens-before 推导 CUDA 跨 block、跨 GPU 与 CPU–GPU 同步，并给出 fence、PTX、性能模型和验证流程。",
            "tags": [
                "CUDA",
                "GPU Memory Model",
                "Atomics",
                "Memory Ordering",
                "PTX",
                "Synchronization"
            ],
            "coverImage": "blogs/CUDA%20Atomic%20Memory%20Model/pic/cuda-atomic-scope-order.svg",
            "coverInBody": true,
            "readingMinutes": 12,
            "content": "blogs/CUDA%20Atomic%20Memory%20Model/content.js?v=67a8a0d39b"
        },
        {
            "slug": "mKernel Multi Node Fused Kernels",
            "title": "mKernel：把多 GPU 融合 Kernel 扩展到多节点 RDMA",
            "date": "2026-10-19",
            "category": "HPC",
            "summary": "拆解 mKernel 如何用 persistent kernel、分层 NVLink/RDMA 数据移动、GPU 命令队列与动态 SM 划分，把计算、节点内通信和跨节点网络压进 tile 级流水线。",
            "tags": [
                "HPC",
                "Multi-GPU",
                "Multi-Node",
                "RDMA",
                "NVLink",
                "Persistent Kernel",
                "Distributed Training"
            ],
            "coverImage": "blogs/mKernel%20Multi%20Node%20Fused%20Kernels/pic/mkernel-multinode-pipeline.svg",
            "coverInBody": true,
            "readingMinutes": 12,
            "content": "blogs/mKernel%20Multi%20Node%20Fused%20Kernels/content.js?v=b7239afd34"
        },
        {
            "slug": "CUDA Programmatic Dependent Launch",
            "title": "CUDA Programmatic Dependent Launch：让有依赖的相邻 Kernel 安全重叠",
            "date": "2026-10-16",
            "category": "HPC",
            "summary": "拆解 CUDA Programmatic Dependent Launch 的 trigger/synchronize 双阶段协议、扩展 launch 与 CUDA Graph 表达，并用资源模型和 CUTLASS 权重预取案例说明何时能真正回收相邻 kernel 之间的等待窗口。",
            "tags": [
                "CUDA",
                "GPU",
                "Hopper",
                "Blackwell",
                "Kernel Launch",
                "CUTLASS",
                "Performance"
            ],
            "coverImage": "blogs/CUDA%20Programmatic%20Dependent%20Launch/pic/cuda-pdl-timeline.svg",
            "coverInBody": true,
            "readingMinutes": 13,
            "content": "blogs/CUDA%20Programmatic%20Dependent%20Launch/content.js?v=772b7ef67c"
        },
        {
            "slug": "Stream K Persistent GEMM",
            "title": "Stream-K 与持久化 GEMM：从 Wave Quantization 到工作中心调度",
            "date": "2026-10-12",
            "category": "CUDA 高性能计算",
            "summary": "从整卡利用率出发，解释传统 data-parallel GEMM 的 wave quantization、持久化 worker、Stream-K 的 K-iteration 分解与 partial-tile fix-up，并给出 CUTLASS 落地、资源模型和可复现 benchmark 方法。",
            "tags": [
                "CUDA",
                "GEMM",
                "CUTLASS",
                "Stream-K",
                "Persistent Kernels",
                "GPU Scheduling"
            ],
            "coverImage": "blogs/Stream%20K%20Persistent%20GEMM/pic/stream-k-persistent-gemm.svg",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/Stream%20K%20Persistent%20GEMM/content.js?v=d25a022f21"
        },
        {
            "slug": "FlashAttention 4 Blackwell",
            "title": "FlashAttention-4：当 Tensor Core 变快后，Attention 为什么要重写流水线",
            "date": "2026-10-09",
            "category": "CUDA 高性能计算",
            "summary": "从 Blackwell 的非对称硬件扩展出发，拆解 FlashAttention-4 如何用全异步 MMA、TMEM、软件指数近似、条件重缩放和 2-CTA 协作重排前后向流水线，并给出性能解读与工程检查清单。",
            "tags": [
                "CUDA",
                "Blackwell",
                "FlashAttention-4",
                "Attention",
                "TMEM",
                "tcgen05",
                "CuTe DSL",
                "Deep Learning Systems"
            ],
            "coverImage": "blogs/FlashAttention%204%20Blackwell/pic/flashattention4-forward-pipeline.png",
            "coverInBody": true,
            "readingMinutes": 14,
            "content": "blogs/FlashAttention%204%20Blackwell/content.js?v=63e88cae97"
        },
        {
            "slug": "Blink CPU Free LLM Inference",
            "title": "Blink：把 LLM Serving 的控制面搬进 GPU 与 SmartNIC",
            "date": "2026-10-02",
            "category": "AI Systems",
            "summary": "从 Blink 论文出发，拆解一种 CPU-free steady-state LLM serving 架构：SmartNIC 处理请求与 RDMA 数据面，GPU 常驻调度器接管 continuous batching、CUDA Graph 与 Paged KV-cache 控制，并分析它的性能边界与工程代价。",
            "tags": [
                "LLM Serving",
                "GPU Systems",
                "SmartNIC",
                "Persistent Kernel",
                "GPUDirect RDMA",
                "KV Cache"
            ],
            "coverImage": "blogs/Blink%20CPU%20Free%20LLM%20Inference/pic/blink-control-data-plane.svg",
            "coverInBody": true,
            "readingMinutes": 12,
            "content": "blogs/Blink%20CPU%20Free%20LLM%20Inference/content.js?v=35925fcd18"
        },
        {
            "slug": "CUDA TMA Async Tensor Copies",
            "title": "CUDA TMA：用描述符、mbarrier 与 Swizzle 重构 Hopper 数据搬运",
            "date": "2026-09-25",
            "category": "CUDA 高性能计算",
            "summary": "从 CUtensorMap、异步代理与 mbarrier 的正确性协议出发，系统讲解 Hopper TMA 的多维搬运、双缓冲、shared-memory swizzle、warp specialization、multicast，以及可落地的性能建模与验证流程。",
            "tags": [
                "CUDA",
                "Hopper",
                "TMA",
                "Async Copy",
                "mbarrier",
                "Shared Memory",
                "CUTLASS",
                "CuTe"
            ],
            "coverImage": "blogs/CUDA%20TMA%20Async%20Tensor%20Copies/pic/tma-async-pipeline.svg",
            "coverInBody": true,
            "readingMinutes": 13,
            "content": "blogs/CUDA%20TMA%20Async%20Tensor%20Copies/content.js?v=4fdafd6104"
        },
        {
            "slug": "CUDA MPS v3 GPU Sharing",
            "title": "CUDA MPS v3：把共享 GPU 变成可声明的多租户资源层",
            "date": "2026-09-21",
            "category": "CUDA 高性能计算",
            "summary": "从 named server、namespace、静态 SM 分区与 locality domain，到 CUDA 13.4 的 cgroup v2 device-memory partitioning，系统拆解 MPS v3 如何把多进程并发升级为可声明、可审计的 GPU 资源控制面。",
            "tags": [
                "CUDA",
                "MPS",
                "MPS v3",
                "GPU Sharing",
                "QoS",
                "Memory Partitioning",
                "cgroup",
                "MLOPart"
            ],
            "coverImage": "blogs/CUDA%20MPS%20v3%20GPU%20Sharing/pic/mps-v3-resource-hierarchy.svg",
            "coverInBody": true,
            "readingMinutes": 16,
            "content": "blogs/CUDA%20MPS%20v3%20GPU%20Sharing/content.js?v=3c7185f192"
        },
        {
            "slug": "Blackwell Tensor Memory tcgen05",
            "title": "Blackwell TMEM 与 tcgen05：第五代 Tensor Core 如何重写 GEMM 数据流",
            "date": "2026-09-18",
            "category": "CUDA 高性能计算",
            "summary": "从 accumulator 数据流、Tensor Memory 生命周期和 producer/consumer pipeline 出发，解释 Blackwell tcgen05 如何缓解寄存器压力，以及工程实现中必须同时核算的 TMEM、SMEM、同步、CTA pair 与 epilogue 成本。",
            "tags": [
                "CUDA",
                "Blackwell",
                "Tensor Memory",
                "tcgen05",
                "Tensor Core",
                "CUTLASS",
                "GEMM",
                "HPC"
            ],
            "coverImage": "blogs/Blackwell%20Tensor%20Memory%20tcgen05/pic/hopper-blackwell-accumulator-flow.svg",
            "coverInBody": true,
            "readingMinutes": 9,
            "content": "blogs/Blackwell%20Tensor%20Memory%20tcgen05/content.js?v=f830d5d6d8"
        },
        {
            "slug": "CUDA Green Contexts",
            "title": "CUDA Green Contexts：用 SM 空间分区隔离延迟敏感任务",
            "date": "2026-09-14",
            "category": "CUDA 高性能计算",
            "summary": "从 stream priority 的非抢占边界出发，拆解 CUDA 13.1 Green Context 的 SM 与 work queue 分区机制、Runtime API 工程流程、性能模型，以及与 MPS、MIG、CUDA Graph 的选择边界。",
            "tags": [
                "CUDA",
                "Green Contexts",
                "GPU Partitioning",
                "QoS",
                "Latency",
                "MPS",
                "MIG",
                "Nsight Systems"
            ],
            "coverImage": "blogs/CUDA%20Green%20Contexts/pic/cuda-green-contexts.svg",
            "coverInBody": true,
            "readingMinutes": 10,
            "content": "blogs/CUDA%20Green%20Contexts/content.js?v=c6df44f759"
        },
        {
            "slug": "CUDA Thread Block Clusters",
            "title": "CUDA Thread Block Clusters：跨 SM 协作与 Distributed Shared Memory",
            "date": "2026-09-11",
            "category": "CUDA 高性能计算",
            "summary": "从执行保证、DSM 地址与同步语义出发，分析 Hopper Thread Block Clusters 的性能和资源模型，并给出 histogram 改造、launch 检查、基准设计与工程实践清单。",
            "tags": [
                "CUDA",
                "Thread Block Clusters",
                "Distributed Shared Memory",
                "Hopper",
                "GPU",
                "HPC",
                "Performance"
            ],
            "coverImage": "blogs/CUDA%20Thread%20Block%20Clusters/pic/cuda-thread-block-clusters.svg",
            "coverInBody": true,
            "readingMinutes": 12,
            "content": "blogs/CUDA%20Thread%20Block%20Clusters/content.js?v=e977a7ef19"
        },
        {
            "slug": "CUDA MPC GPU Native Control",
            "title": "CudaMPC：把实时模型预测控制压进一个持久化 CUDA Kernel",
            "date": "2026-09-08",
            "category": "Scientific Computing",
            "summary": "阅读 CudaMPC 论文后的一篇 GPU 科学计算笔记：为什么把优化器写成 PyTorch 算子序列仍会被 kernel launch 与 VRAM 流量拖慢，以及如何用时间域并行 ADMM、共享内存常驻和邻居原子同步实现 GPU-native MPC。",
            "tags": [
                "CUDA",
                "GPU",
                "MPC",
                "ADMM",
                "Scientific Computing",
                "Robotics",
                "Kernel Fusion"
            ],
            "coverImage": "blogs/CUDA%20MPC%20GPU%20Native%20Control/pic/cudampc-figure-1.jpg",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/CUDA%20MPC%20GPU%20Native%20Control/content.js?v=6032d6cffe"
        },
        {
            "slug": "ARK KV Cache Routing",
            "title": "ARK：让分离式 LLM Serving 的 KV Cache 传输避开网络碰撞",
            "date": "2026-08-31",
            "category": "AI Systems",
            "summary": "阅读 ARK、llm-d disaggregated serving 和 KV cache 互联网化相关资料后的一篇系统笔记，解释为什么 prefill/decode 分离会把 KV cache 传输推到数据中心网络关键路径上，以及如何用路径预留和碰撞规避降低首 token 与尾延迟。",
            "tags": [
                "AI Systems",
                "LLM Serving",
                "Disaggregated Inference",
                "KV Cache",
                "Datacenter Network",
                "GPU Systems"
            ],
            "coverImage": "blogs/ARK%20KV%20Cache%20Routing/pic/ark-figure-1-annotated.png",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/ARK%20KV%20Cache%20Routing/content.js?v=0228dcafcc"
        },
        {
            "slug": "Transparent GPU Checkpointing",
            "title": "GPU 透明 Checkpoint：从应用级保存到 CPU-GPU 统一快照",
            "date": "2026-08-17",
            "category": "GPU Systems",
            "summary": "阅读 CRIUgpu、NVIDIA cuda-checkpoint 和 Kubernetes checkpoint/restore 进展后的一篇系统笔记，解释为什么 GPU 作业透明迁移长期困难，以及如何用驱动级 GPU 状态保存、CRIU 插件和容器镜像化 checkpoint 把抢占、迁移和故障恢复做成基础设施能力。",
            "tags": [
                "HPC",
                "GPU",
                "CUDA",
                "Checkpoint",
                "Kubernetes",
                "Fault Tolerance"
            ],
            "coverImage": "blogs/Transparent%20GPU%20Checkpointing/pic/transparent-gpu-checkpointing.svg",
            "coverInBody": true,
            "readingMinutes": 9,
            "content": "blogs/Transparent%20GPU%20Checkpointing/content.js?v=975370c560"
        },
        {
            "slug": "Fault Tolerant LLM Training",
            "title": "100K GPU 训练容错：从全局重启到副本级异步恢复",
            "date": "2026-08-10",
            "category": "AI Systems",
            "summary": "阅读 FT-HSDP、ByteRobust、TierCheck 和 MegaScale 后的一篇系统笔记，解释十万 GPU 级 LLM 训练为什么不能再依赖全局同步重启，以及如何用副本级容错、快速诊断和分层 checkpoint 把故障恢复塞进训练流水线。",
            "tags": [
                "HPC",
                "GPU",
                "Distributed Training",
                "Fault Tolerance",
                "LLM Systems"
            ],
            "coverImage": "blogs/Fault%20Tolerant%20LLM%20Training/pic/source-ft-hsdp-architecture.png",
            "coverInBody": true,
            "readingMinutes": 8,
            "content": "blogs/Fault%20Tolerant%20LLM%20Training/content.js?v=80384ede36"
        },
        {
            "slug": "FlashInfer Inference Kernel Stack",
            "title": "FlashInfer：把 LLM Serving 的动态性压进可组合 GPU Kernel 栈",
            "date": "2026-08-02",
            "category": "AI Systems",
            "summary": "读 FlashInfer 论文和 NVIDIA 官方介绍后的一篇系统笔记，重点解释它如何用统一 KV 表示、JIT attention template、plan/run 接口和 CUDAGraph-safe 调度，把复杂 LLM 推理请求落到高性能 GPU kernel。",
            "tags": [
                "AI Systems",
                "LLM Serving",
                "CUDA",
                "FlashInfer",
                "GPU Kernel"
            ],
            "coverImage": "blogs/FlashInfer%20Inference%20Kernel%20Stack/pic/source-flashinfer-design.png",
            "coverInBody": true,
            "readingMinutes": 7,
            "content": "blogs/FlashInfer%20Inference%20Kernel%20Stack/content.js?v=cb3297b83f"
        },
        {
            "slug": "Tensor Core SpMM",
            "title": "Tensor Core SpMM：把不规则稀疏矩阵乘法送进矩阵引擎",
            "date": "2026-07-27",
            "category": "CUDA 高性能计算",
            "summary": "阅读 Acc-SpMM、cuTeSpMM 和 NVIDIA cuSPARSE 资料后的一篇系统笔记，解释 SpMM 为什么难以直接吃满 Tensor Core，以及重排序、压缩格式、流水线和稀疏感知负载均衡如何把通用稀疏矩阵映射到高吞吐 GPU 矩阵引擎。",
            "tags": [
                "CUDA",
                "Tensor Core",
                "SpMM",
                "Sparse Matrix",
                "HPC",
                "Deep Learning"
            ],
            "coverImage": "blogs/Tensor%20Core%20SpMM/pic/source-acc-spmm-overview.png",
            "coverInBody": true,
            "readingMinutes": 10,
            "content": "blogs/Tensor%20Core%20SpMM/content.js?v=4c9a63195b"
        },
        {
            "slug": "CUDA Tile Cpp Kernels",
            "title": "CUDA Tile C++：把 Tensor Core Kernel 提升到 tile 级抽象",
            "date": "2026-07-24",
            "category": "CUDA 高性能计算",
            "summary": "阅读 CUDA 13.1/13.3 官方资料后的一篇系统笔记，解释 CUDA Tile C++ 为什么出现、它如何用 tile kernel 与 Tile IR 抽象 Tensor Core/TMA/shared memory 细节，以及这种模型适合哪些 GPU kernel 开发场景。",
            "tags": [
                "CUDA",
                "GPU",
                "Tile Programming",
                "Tensor Core",
                "Compiler",
                "HPC"
            ],
            "coverImage": "blogs/CUDA%20Tile%20Cpp%20Kernels/pic/cuda-tile-cpp-framework.png",
            "coverInBody": true,
            "readingMinutes": 10,
            "content": "blogs/CUDA%20Tile%20Cpp%20Kernels/content.js?v=a6e954df3e"
        },
        {
            "slug": "MXFP8 LLM Training",
            "title": "MXFP8 训练 LLM：从低精度算力到稳定预训练配方",
            "date": "2026-07-20",
            "category": "HPC",
            "summary": "阅读 2024-2026 年 FP8/MXFP8 训练论文和工程资料后的一篇系统笔记，讨论 LLM 预训练为什么需要 microscaling、哪些张量能进 FP8、如何处理 outlier 和长期稳定性，以及在 GPU 训练栈中落地的验证流程。",
            "tags": [
                "HPC",
                "GPU",
                "FP8",
                "MXFP8",
                "LLM Training",
                "Deep Learning Systems"
            ],
            "coverImage": "blogs/MXFP8%20LLM%20Training/pic/source-mxfp8-training-workflow.png",
            "coverInBody": true,
            "readingMinutes": 8,
            "content": "blogs/MXFP8%20LLM%20Training/content.js?v=d84dd7bc7b"
        },
        {
            "slug": "ParallelKittens Multi GPU Kernels",
            "title": "ParallelKittens：把多 GPU 通信写进 CUDA Kernel",
            "date": "2026-07-20",
            "category": "AI Systems",
            "summary": "读 ParallelKittens 与 ThunderKittens 多 GPU kernel 系列后的一篇系统笔记：为什么标准通信库不总适合细粒度 AI kernel，PK 如何用 peer memory、NVLink/NVSwitch 与 tile 级流水线把通信和计算放到同一个 CUDA kernel 里。",
            "tags": [
                "CUDA",
                "Multi-GPU",
                "AI Systems",
                "NVLink",
                "Kernel Optimization"
            ],
            "coverImage": "blogs/ParallelKittens%20Multi%20GPU%20Kernels/pic/source-parallelkittens-principles.png",
            "coverInBody": true,
            "readingMinutes": 8,
            "content": "blogs/ParallelKittens%20Multi%20GPU%20Kernels/content.js?v=33edd497ab"
        },
        {
            "slug": "UVM Oversubscription DL Training",
            "title": "UVM 显存超订阅训练：把统一内存做成可控的分层内存系统",
            "date": "2026-07-17",
            "category": "CUDA 高性能计算",
            "summary": "阅读 EuroMLSys 2025 UVM 深度学习训练分析、NVIDIA CUDA Unified Memory/HMM 文档和 Shared Virtual Memory 研究后的一篇工程笔记，讨论 GPU 显存超订阅为什么会慢，以及如何用工作集拆分、prefetch、checkpoint/offload 和 profiling 把它做成可控训练策略。",
            "tags": [
                "CUDA",
                "GPU Memory",
                "Unified Memory",
                "Deep Learning Training",
                "HPC",
                "Performance"
            ],
            "coverImage": "blogs/UVM%20Oversubscription%20DL%20Training/pic/uvm-oversubscription-dl-training.png",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/UVM%20Oversubscription%20DL%20Training/content.js?v=5c6e5f4f7f"
        },
        {
            "slug": "FlashMLA MLA Decoding",
            "title": "FlashMLA 与 MLA 解码：把长上下文推理的带宽账算清楚",
            "date": "2026-07-13",
            "category": "CUDA 高性能计算",
            "summary": "阅读 FlashMLA、FlashMLA-ETAP、FlashInfer、SnapMLA 和 DeepSeek-V3 技术报告后的一篇系统笔记，解释 Multi-head Latent Attention 为什么能减少 KV cache，FlashMLA 类内核如何围绕 Hopper Tensor Core、paged KV cache、转置流水线和 FP8 量化优化长上下文 decode。",
            "tags": [
                "CUDA",
                "GPU",
                "LLM Serving",
                "Attention Kernel",
                "FlashMLA",
                "MLA",
                "Hopper"
            ],
            "coverImage": "blogs/FlashMLA%20MLA%20Decoding/pic/source-deepseek-v3-architecture.png",
            "coverInBody": true,
            "readingMinutes": 10,
            "content": "blogs/FlashMLA%20MLA%20Decoding/content.js?v=119df471ea"
        },
        {
            "slug": "Load Aware Prefill Deflection",
            "title": "Kairos：分离式 LLM Serving 里的负载感知 Prefill Deflection",
            "date": "2026-07-10",
            "category": "AI Systems",
            "summary": "阅读 2026 年 Kairos / Load-Aware Prefill Deflection、Splitwise、vLLM 与 BulletServe 相关资料后的一篇系统笔记，解释为什么预填充-解码分离后 prefill 队列和 KV 传输会成为 TTFT 尾延迟瓶颈，以及如何用 TBT 安全的 chunked prefill 把部分请求借道 decode 节点执行。",
            "tags": [
                "AI Systems",
                "LLM Serving",
                "Disaggregated Inference",
                "Scheduling",
                "KV Cache",
                "vLLM"
            ],
            "coverImage": "blogs/Load%20Aware%20Prefill%20Deflection/pic/source-kairos-architecture.png",
            "coverInBody": true,
            "readingMinutes": 10,
            "content": "blogs/Load%20Aware%20Prefill%20Deflection/content.js?v=ef4175f541"
        },
        {
            "slug": "CXL Sparse KV Cache",
            "title": "SAC：用 CXL 重新设计稀疏注意力的 KV Cache",
            "date": "2026-07-07",
            "category": "AI Systems",
            "summary": "读 SAC 与 KV cache 分层管理相关工作的笔记：当长上下文 LLM 进入稀疏注意力时代，传统 RDMA 全量预取 prefix KV 的方式会浪费带宽和本地内存；CXL 的细粒度 load/store 语义则让按需读取 top-k KV 成为可能。",
            "tags": [
                "AI Systems",
                "LLM Inference",
                "KV Cache",
                "CXL",
                "Sparse Attention"
            ],
            "coverImage": "blogs/CXL%20Sparse%20KV%20Cache/pic/source-sac-workflow.png",
            "coverInBody": true,
            "readingMinutes": 9,
            "content": "blogs/CXL%20Sparse%20KV%20Cache/content.js?v=948e3b6631"
        },
        {
            "slug": "NCCL Protocols and Algorithms",
            "title": "NCCL 内部机制：从 Channels、Protocols 到 Ring/Tree",
            "date": "2026-07-03",
            "category": "HPC",
            "summary": "阅读 Demystifying NCCL、NVIDIA NCCL 文档和官方主页后的一篇系统笔记，解释 NCCL 为什么不只是一个 all-reduce API，而是一套把 GPU、CPU、NIC、拓扑、协议和算法组织成通信时间线的 runtime。",
            "tags": [
                "HPC",
                "GPU Communication",
                "NCCL",
                "Distributed Training",
                "Collective Communication",
                "AI Systems"
            ],
            "coverImage": "blogs/NCCL%20Protocols%20and%20Algorithms/pic/source-nccl-partitioning.png",
            "coverInBody": true,
            "readingMinutes": 9,
            "content": "blogs/NCCL%20Protocols%20and%20Algorithms/content.js?v=57a5f3dafc"
        },
        {
            "slug": "CUDA Agent Kernel Generation",
            "title": "CUDA Agent：让模型学会写高性能 CUDA Kernel",
            "date": "2026-06-28",
            "category": "CUDA 高性能计算",
            "summary": "读 CUDA Agent、KernelBench 与 PyTorch torch.compile 文档后的一篇系统笔记，解释为什么自动 CUDA kernel 生成不能只靠一次性代码补全，以及 CUDA Agent 如何用任务合成、受保护执行环境和长程强化学习训练出可验证的优化能力。",
            "tags": [
                "CUDA",
                "GPU",
                "AI Systems",
                "Kernel Generation",
                "Reinforcement Learning",
                "KernelBench"
            ],
            "coverImage": "blogs/CUDA%20Agent%20Kernel%20Generation/pic/source-cuda-agent-agent-loop.png",
            "coverInBody": true,
            "readingMinutes": 10,
            "content": "blogs/CUDA%20Agent%20Kernel%20Generation/content.js?v=c91aea5eae"
        },
        {
            "slug": "CUDA Graph LLM Serving",
            "title": "CUDA Graph 与 LLM Serving：从启动开销到动态图执行",
            "date": "2026-06-19",
            "category": "HPC",
            "summary": "阅读 2025-2026 年 CUDA Graph、LLM serving 和 GPU 通信系统论文后的一篇工程笔记，讨论为什么 CUDA Graph 能降低 launch overhead，却仍要面对冷启动、动态 shape、通信图和 megakernel 边界。",
            "tags": [
                "HPC",
                "GPU",
                "CUDA Graph",
                "LLM Serving",
                "Runtime",
                "Performance"
            ],
            "coverImage": "blogs/CUDA%20Graph%20LLM%20Serving/pic/source-foundry-workflow.png",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/CUDA%20Graph%20LLM%20Serving/content.js?v=117354dfd8"
        },
        {
            "slug": "Resource Aware GPU Overlap",
            "title": "资源感知的 GPU 训练重叠：让通信真正跑起来",
            "date": "2026-06-15",
            "category": "HPC",
            "summary": "阅读近期 GPU 分布式训练论文后的一篇工程笔记，讨论计算-通信重叠为什么会被资源竞争削弱，以及如何用 occupancy shaping、通信流优先级和 timeline profiling 把 overlap 做成可控优化。",
            "tags": [
                "HPC",
                "GPU",
                "CUDA",
                "Distributed Training",
                "Communication",
                "Performance"
            ],
            "coverImage": "blogs/Resource%20Aware%20GPU%20Overlap/pic/source-overlap-execution.png",
            "coverInBody": true,
            "readingMinutes": 9,
            "content": "blogs/Resource%20Aware%20GPU%20Overlap/content.js?v=b4ba7c97c5"
        },
        {
            "slug": "MoE Expert Parallel Communication",
            "title": "MoE 推理的 Expert Parallel 通信：从 DeepEP 到 NCCL EP",
            "date": "2026-06-01",
            "category": "AI",
            "summary": "阅读 2025-2026 年 MoE 推理与分布式 LLM inference 相关论文后的一篇技术笔记，梳理 DeepEP、MegaScale-Infer、TokenWeave 和 NCCL EP 如何把 expert dispatch、compute 与 combine 排成更紧凑的 GPU 通信流水线。",
            "tags": [
                "MoE",
                "Expert Parallelism",
                "GPU Communication",
                "LLM Inference",
                "CUDA",
                "Distributed Systems"
            ],
            "coverImage": "blogs/MoE%20Expert%20Parallel%20Communication/pic/source-nccl-ep-architecture.png",
            "coverInBody": true,
            "readingMinutes": 8,
            "content": "blogs/MoE%20Expert%20Parallel%20Communication/content.js?v=44edc8c7f3"
        },
        {
            "slug": "CUDA Performance Programming 1",
            "title": "CUDA 高性能编程（1）：从分支发散、寄存器到编译目标",
            "date": "2026-05-29",
            "category": "CUDA 编程基础",
            "summary": "第一篇 CUDA 高性能编程学习笔记，梳理 warp 分支发散、寄存器压力与 local memory spill、PTX/SASS 编译目标，以及 P-state 对性能观察的影响。",
            "tags": [
                "CUDA",
                "GPU",
                "Performance",
                "Register",
                "PTX",
                "SASS"
            ],
            "coverImage": "blogs/CUDA%20Performance%20Programming%201/pic/cuda-performance-basics.png",
            "coverInBody": true,
            "readingMinutes": 8,
            "content": "blogs/CUDA%20Performance%20Programming%201/content.js?v=651e302cb2"
        },
        {
            "slug": "GPU Supercomputer Communication 2026",
            "title": "2025-2026 GPU 超算通信优化：从 Collective Library 到 GPU-Driven Runtime",
            "date": "2026-05-29",
            "category": "HPC",
            "summary": "阅读近两年 GPU 超算通信与高性能计算方法论文后的一篇技术笔记，梳理 PCCL、Frontier All-to-All、GICC 和 HC-SpMM 背后的共同思路：把通信、计算和资源管理放到更贴近硬件时间线的位置。",
            "tags": [
                "HPC",
                "GPU",
                "Communication",
                "Collective",
                "Runtime",
                "Distributed Training"
            ],
            "coverImage": "blogs/GPU%20Supercomputer%20Communication%202026/pic/source-hierarchical-allgather.png",
            "coverInBody": true,
            "readingMinutes": 9,
            "content": "blogs/GPU%20Supercomputer%20Communication%202026/content.js?v=8cda2fc4a8"
        },
        {
            "slug": "KVServe KV Cache Compression",
            "title": "KVServe：让 KV Cache 压缩跟着服务状态走",
            "date": "2026-05-29",
            "category": "AI",
            "summary": "读 KVServe、Dynamo、Mooncake 和 DistServe 后的一篇系统笔记，解释分离式 LLM 推理为什么会把 KV cache 推到网络关键路径上，以及 KVServe 如何用服务感知的压缩策略降低通信瓶颈。",
            "tags": [
                "AI Systems",
                "LLM Serving",
                "KV Cache",
                "Disaggregated Inference",
                "vLLM"
            ],
            "coverImage": "blogs/KVServe%20KV%20Cache%20Compression/pic/source-kvserve-architecture.png",
            "coverInBody": true,
            "readingMinutes": 11,
            "content": "blogs/KVServe%20KV%20Cache%20Compression/content.js?v=05f21c8545"
        },
        {
            "slug": "GPU Initiated Communication",
            "title": "GPU-Initiated Communication：把通信控制权交还给 GPU",
            "date": "2026-05-28",
            "category": "HPC",
            "summary": "读几篇近期 HPC 与分布式 GPU 训练论文后的一篇方法笔记，重点解释 GICC 如何让 GPU 内核直接触发跨节点通信，从而减少 host 介入并提升计算-通信重叠。",
            "tags": [
                "High Performance Compute",
                "GPU",
                "Communication Overlap",
                "Distributed Systems"
            ],
            "coverImage": "blogs/GPU%20Initiated%20Communication/pic/source-gicc-overview.png",
            "coverInBody": true,
            "readingMinutes": 6,
            "content": "blogs/GPU%20Initiated%20Communication/content.js?v=1352ce67b2"
        }
    ],
    "album": [
        {
            "slug": "Ishigaki Island 2026",
            "title": "石垣岛风景",
            "date": "2026-11-28",
            "summary": "借着来石垣岛出差的机会，抽空快速环岛打卡，浅浅旅游了一下。",
            "tags": [
                "Album",
                "Travel",
                "Ishigaki",
                "Okinawa"
            ],
            "image": "album/Ishigaki%20Island%202026/01-fusaki-angel-pier.png",
            "images": [
                "album/Ishigaki%20Island%202026/01-fusaki-angel-pier.png",
                "album/Ishigaki%20Island%202026/02-angel-pier.png",
                "album/Ishigaki%20Island%202026/03-clouds-from-plane.png",
                "album/Ishigaki%20Island%202026/04-island-goat.png",
                "album/Ishigaki%20Island%202026/05-stalactite-cave-entrance.png",
                "album/Ishigaki%20Island%202026/06-stalactite-cave-lights.png",
                "album/Ishigaki%20Island%202026/07-stalactite-cave-purple.png",
                "album/Ishigaki%20Island%202026/08-port-boxer-statue.png"
            ],
            "markdown": "# 石垣岛风景\n\n借着来石垣岛出差的机会，抽空快速环岛打卡，浅浅旅游了一下。\n\n海边、钟乳洞、路上遇到的小羊，还有回程飞机上看到的云。行程很赶，但也算把石垣岛大致转了一圈。\n\n先把这几张照片放在这里。"
        },
        {
            "slug": "CANDAR 2026 Conference",
            "title": "参加CANDAR学会记录",
            "date": "2026-11-24",
            "summary": "去石垣岛参加 CANDAR 2026，记录一下这次参会和获奖。",
            "tags": [
                "Album",
                "Research",
                "Conference",
                "CANDAR",
                "PDAA"
            ],
            "image": "album/CANDAR%202026%20Conference/01-speaker-badge.png",
            "images": [
                "album/CANDAR%202026%20Conference/01-speaker-badge.png",
                "album/CANDAR%202026%20Conference/02-best-paper-certificate.png",
                "album/CANDAR%202026%20Conference/03-award-ceremony.png"
            ],
            "markdown": "# 参加CANDAR学会记录\n\n2026 年 11 月，去石垣岛参加 CANDAR 2026。\n\n这次留下了三张照片：胸牌、PDAA Best Paper Award 证书，还有颁奖现场。拿到奖很开心，值得记一下。\n\n先放在这里，留个纪念。"
        },
        {
            "slug": "Shimane and Tottori 2026",
            "title": "岛根与鸟取，留一点遗憾给下次",
            "date": "2026-10-08",
            "summary": "去了岛根和鸟取，在柯南作者的故乡遇见熟悉的身影；没赶上鸟取沙丘的日落，却被岛根一路的风景惊艳到了。",
            "tags": [
                "Album",
                "Travel",
                "Shimane",
                "Tottori",
                "Conan"
            ],
            "image": "album/Shimane%20and%20Tottori%202026/conan-hokuei.jpg",
            "images": [
                "album/Shimane%20and%20Tottori%202026/conan-hokuei.jpg"
            ],
            "markdown": "# 岛根与鸟取，留一点遗憾给下次\n\n这次去了岛根和鸟取。\n\n鸟取是《名侦探柯南》作者青山刚昌的故乡，沿途能遇见很多熟悉的柯南元素。站在这尊柯南像前，忽然有一种从漫画和动画里走进现实的感觉，也让这段山阴之旅多了一点特别的仪式感。\n\n原本还想去鸟取沙丘看日落，可惜行程没有赶上。没能看到夕阳落在沙丘上的样子，确实有点遗憾，不过也正好给下一次再来留下了理由。\n\n相比之下，岛根一路的风景完全超出了预期。海岸、山野和小城在阳光下都显得很开阔，路上的每一段景色都很舒服。岛根真的超级漂亮，是这趟旅行里最让人惊喜的地方。\n\n把这张照片留在随笔里，记下一次有惊喜、也有一点未完成的山阴之旅。"
        },
        {
            "slug": "July 31 Sky 2026",
            "title": "7月31日的天空",
            "date": "2026-07-31",
            "summary": "7月31日傍晚，抬头看见这样一片被晚霞染亮的天空，忽然觉得很幸运；这样的天色，以前在成都真的很少看见。",
            "tags": [
                "Album",
                "Sky",
                "Evening",
                "Hiroshima"
            ],
            "image": "album/July%2031%20Sky%202026/july-31-sky.jpg",
            "images": [
                "album/July%2031%20Sky%202026/july-31-sky.jpg"
            ],
            "markdown": "# 7月31日的天空\n\n7月31日傍晚，天空被晚霞一点点染开。\n\n蓝色还没有完全退去，粉色和橘色已经沿着云层铺了过来，远处的山和城市轮廓慢慢暗下去，路灯亮起来的时候，整个天空反而显得更清楚。\n\n以前在成都，很少能看见这样干净、开阔、层次分明的天空。很多时候抬头只是一片灰白，偶尔有光，也很快被云和雾气揉散。来到这里之后，才发现傍晚的天空原来也可以这么明亮、安静，像是一天快结束时留下的一点温柔。\n\n把这张照片放在这里，记下这个普通但很好看的黄昏。"
        },
        {
            "slug": "July 27 Birthday Malatang 2026",
            "title": "生日这天的麻辣烫",
            "date": "2026-07-27",
            "summary": "7月27日生日这天，在日本吃了一次麻辣烫。没想到麻辣烫到了日本，居然也能变成一种时尚单品，还很受樱花妹欢迎。",
            "tags": [
                "Album",
                "Birthday",
                "Malatang",
                "Japan"
            ],
            "image": "album/July%2027%20Birthday%20Malatang%202026/birthday-malatang.jpg",
            "images": [
                "album/July%2027%20Birthday%20Malatang%202026/birthday-malatang.jpg"
            ],
            "markdown": "# 生日这天的麻辣烫\n\n7月27日，生日这天，在日本吃了一次麻辣烫。\n\n以前想到麻辣烫，总觉得它是很日常、很接地气的东西：热汤、辣油、丸子、蔬菜、面，最好再加一点随手拿的饮料。没想到到了日本，它居然换了一种画风，店里干净明亮，锅和餐具颜色也很醒目，端上来的时候甚至有点像被重新包装过的流行单品。\n\n更有意思的是，这边很多樱花妹也超爱吃麻辣烫。看着大家认真选菜、调辣度、拍照，再把一锅热气腾腾的麻辣烫当成今天的小确幸，忽然觉得这个东西也完成了一次奇妙的跨文化旅行。\n\n生日当天吃到这一碗，挺开心的。麻辣烫还是熟悉的麻辣烫，只是在日本，它突然多了一点时尚感。"
        },
        {
            "slug": "暮光白强袭自由高达",
            "title": "暮光白强袭自由高达",
            "date": "2026-06-01",
            "summary": "前段时间拼好的暮光白强袭自由高达，白色机体在黑色背景里显得很干净，也更能看出强袭自由展开后的线条感。",
            "tags": [
                "Album",
                "Gundam",
                "Gunpla",
                "Strike Freedom"
            ],
            "image": "album/%E6%9A%AE%E5%85%89%E7%99%BD%E5%BC%BA%E8%A2%AD%E8%87%AA%E7%94%B1%E9%AB%98%E8%BE%BE/twilight-white-strike-freedom-gundam.png",
            "images": [
                "album/%E6%9A%AE%E5%85%89%E7%99%BD%E5%BC%BA%E8%A2%AD%E8%87%AA%E7%94%B1%E9%AB%98%E8%BE%BE/twilight-white-strike-freedom-gundam.png"
            ],
            "markdown": "# 暮光白强袭自由高达\n\n这是前段时间拼好的暮光白强袭自由高达。\n\n相比常见配色，这套暮光白的观感会更冷静一些：大面积白色装甲压住了强袭自由本身很张扬的轮廓，透明蓝和银灰色细节则把机体的层次感慢慢托出来。展开背包和武装之后，整个姿态还是很有压迫感，但画面不会显得太吵。\n\n黑色背景下拍出来的效果也不错，白色装甲的边线、肩部和翼状单元的分件都更清楚。拼完之后回头看，这台机体最吸引人的地方大概就是这种反差：配色很安静，展开时却依然很有主角机的气势。"
        },
        {
            "slug": "April Sakura in Japan",
            "title": "日本四月的夜樱",
            "date": "2026-05-29",
            "summary": "四月的日本，夜里的樱花被灯光照亮，像把春天轻轻挂在屋檐和枝头。",
            "tags": [
                "Album",
                "Sakura",
                "Japan",
                "Spring"
            ],
            "image": "album/April%20Sakura%20in%20Japan/april-sakura-night.jpg",
            "images": [
                "album/April%20Sakura%20in%20Japan/april-sakura-night.jpg"
            ],
            "markdown": "# 日本四月的夜樱\n\n四月的日本真的很适合看樱花。\n\n白天的樱花当然漂亮，柔软、明亮，像春天本身从枝头慢慢展开；但夜里的樱花又是另一种感觉。灯光从屋檐、庭院和路边一点点照上去，花瓣被映得发亮，树枝却还留在深色的夜空里，于是整棵树像忽然安静下来，只把最轻的部分交给人看。\n\n这种美不是很喧闹的。它更像是走在路上突然抬头，看见一树花正好盛开，然后心里很自然地停了一下：啊，原来四月已经走到这里了。\n\n日本四月的樱花真好看。哪怕只是夜里路过的一眼，也会让人想把它留下来。"
        },
        {
            "slug": "Conan Movie 2026",
            "title": "Conan Movie 2026",
            "date": "2026-04-26",
            "summary": "记录一次去看今年名侦探柯南新剧场版的日常，像给这一年的影院记忆按下一枚小书签。",
            "tags": [
                "Album",
                "Movie",
                "Conan",
                "Cinema"
            ],
            "image": "album/Conan%20Movie%202026/conan-2026.jpg",
            "images": [
                "album/Conan%20Movie%202026/conan-2026.jpg"
            ],
            "markdown": "# Conan Movie 2026\n\n去看了今年的《名侦探柯南》新剧场版。\n\n每年剧场版都有一种很固定的仪式感：海报、影院、片头熟悉的节奏，还有最后走出影厅时那种“今年也看过了”的确认感。\n\n这张图就留在随笔区，作为 2026 年的一枚小书签。"
        },
        {
            "slug": "Fujitsu SRL Exchange Meeting 2025",
            "title": "富士通 SRL 合作交流会",
            "date": "2025-10-10",
            "summary": "2025 年 10 月 10 日，参加富士通 SRL 合作交流会，和来自京都大学、东京科学大学、筑波大学、广岛大学等高校的教授与学生一起汇报、交流。",
            "tags": [
                "Album",
                "Research",
                "Fujitsu SRL",
                "Exchange"
            ],
            "image": "album/Fujitsu%20SRL%20Exchange%20Meeting%202025/fujitsu-srl-exchange-meeting-2025.jpg",
            "images": [
                "album/Fujitsu%20SRL%20Exchange%20Meeting%202025/fujitsu-srl-exchange-meeting-2025.jpg"
            ],
            "markdown": "# 富士通 SRL 合作交流会\n\n2025 年 10 月 10 日，参加富士通 SRL 合作交流会。\n\n这次交流会聚集了来自多所知名大学的教授与学生，包括京都大学、东京科学大学、筑波大学、广岛大学等。大家围绕各自的研究进展进行汇报，也在讨论中交换了很多关于研究问题、技术路线和未来合作方向的想法。\n\n这种场合最有价值的地方，不只是正式报告本身，还有报告之间的提问、会后的讨论，以及不同背景的人在同一个问题上给出的不同视角。对研究来说，这些面对面的交流往往能把一些原本模糊的想法推得更清楚。\n\n最后一天结束后，晚上大家一起吃饭、喝酒、聊天。正式的议程结束了，但交流还在继续。把这张照片留在随笔里，记录一次很充实的合作交流经历。"
        },
        {
            "slug": "Mazda HQ Internship 2025",
            "title": "马自达本社实习",
            "date": "2025-09-25",
            "summary": "2025 年 9 月 25 日，留下一张马自达本社实习时的临时通行证照片，纪念那段真正走进企业现场的经历。",
            "tags": [
                "Album",
                "Mazda",
                "Internship",
                "Hiroshima"
            ],
            "image": "album/Mazda%20HQ%20Internship%202025/mazda-hq-internship-gate-pass.jpg",
            "images": [
                "album/Mazda%20HQ%20Internship%202025/mazda-hq-internship-gate-pass.jpg"
            ],
            "markdown": "# 马自达本社实习\n\n2025 年 9 月 25 日，去了马自达本社实习。\n\n这张临时通行证本身很普通，但对我来说它像一个很具体的坐标：那一天不是只在资料、论文和项目里理解工程，而是真的走进企业现场，去感受一家公司怎样组织产品、技术、流程和人。\n\n实习经历不一定会留下很多宏大的瞬间，更多时候是一些细节：桌面、工牌、会议、说明、路线，还有自己一边观察一边把很多想法慢慢对上的过程。\n\n把这张照片放在这里，纪念那段去马自达本社实习的经历。以后再回头看，希望还能想起当时那种新鲜、紧张，也有一点兴奋的心情。"
        }
    ]
};
