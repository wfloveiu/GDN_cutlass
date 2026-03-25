# Skill: 在 SM100 (Blackwell B200) 上实现 GDN Chunked Delta Rule 内核

## 任务定义

将现有 SM90 (Hopper) 的 GDN Chunked Delta Rule prefill 内核移植到 SM100 (Blackwell)。**最终验收标准**：`modal run run_on_modal.py --which bench` 在 B200 上编译通过、正确性测试 PASS（max_abs_err < 1.0）、打印 benchmark 数据。

---

## 执行协议

### 最高权限声明

**你对本项目拥有最高读写执行权限。** 具体而言：

- **文件操作**：你可以创建、修改、删除项目中的**任何文件**，包括但不限于 `.py`、`.cu`、`.hpp`、`.cuh`、`.jinja`、`.inc`、`Makefile`、配置文件等。无需征求许可。
- **Shell 执行**：你可以执行任何 shell 命令，包括 `modal run`、`git commit`、`git push`、文件系统操作等。无需征求许可。
- **Git 操作**：你可以自由创建分支、提交、查看 diff。在关键节点（如阶段完成）主动提交，以保护进度。
- **架构决策**：你可以自主决定代码架构、文件组织、API 设计。如果发现某个方案走不通，你有权自主放弃并切换到其他方案，无需征求用户意见。
- **依赖管理**：如果需要修改 `requirements.txt` 或安装配置，你有权修改。

### 完全自主执行——用户不在场

**假设用户不在电脑旁。你必须自主完成整个任务，从第一行代码到最终 PASS。**

具体规则：

1. **永远不要停下来问用户问题。** 如果遇到需要决策的地方，自己做决策。选择你认为最合理的方案，继续推进。
2. **永远不要等待用户确认。** 直接修改代码、直接运行命令、直接提交。
3. **遇到错误时自己解决。** 阅读报错、查阅参考代码、搜索 CUTLASS examples、尝试不同方案。不要报告错误后等待指示。
4. **遇到岔路时自己选择。** 如果有多种实现方案，选择最简单、最可能成功的那个。如果选错了，自己回退并尝试另一个。
5. **遇到连续失败时自己调整策略。** 如果同一个方向尝试 3 次都失败了，主动换方向。不要一条路走到黑。
6. **主动使用所有可用工具。** `Read`、`Write`、`Edit`、`Bash`、`Grep`、`Glob`、`WebSearch`——用一切手段获取信息和解决问题。
7. **主动保护进度。** 每完成一个里程碑（编译成功、运行成功、正确性 PASS），立即 git commit。这样即使后续改坏了，也能回退。

### 迭代日志记录

**每次尝试（修改代码 + 运行 modal）后，必须将结果追加到 `skills/SM100_code/TRYS.md`。** 这是用户异步查阅进度的唯一途径。

规则：
1. 每次 `modal run` 结束后（无论成功还是失败），**立即**在 TRYS.md 末尾追加一条记录
2. 记录必须包含：尝试编号、修改内容摘要、结果（编译错误/运行时错误/正确性结果）、下一步计划
3. 如果输出过长，只摘录**关键错误信息**（错误类型 + 文件名 + 行号），不要贴完整 log
4. 格式参见 `skills/SM100_code/TRYS.md` 中的 example

### 工作流：编译-修复循环

这是一个**编译驱动**的任务。你必须反复执行以下循环，直到最终成功：

```
while True:
    1. 修改代码
    2. 运行 `modal run run_on_modal.py --which bench`
    3. 阅读完整输出
    4. 将结果追加到 skills/SM100_code/TRYS.md
    5. 如果编译报错 → 修复代码，回到 1
    6. 如果运行时报错 → 修复代码，回到 1
    7. 如果正确性 FAIL → 修复逻辑，回到 1
    8. 如果 PASS + benchmark 数据打印 → git commit，完成！
```

**这个循环可能需要执行几十次。这是正常的。** CUDA/CUTLASS 内核开发就是这样：编译报错→修→再编译→新报错→再修。不要因为报错多就认为方向错了——只有连续多次同类报错无法解决时才需要换方向。

### 迭代策略：先跑通，再优化

**不要**试图一次写出完美的 SM100 内核。按以下优先级推进：

1. **阶段一：先让 SM90 代码在 B200 上编译运行**（修复 gencode 兼容性）——这是最快出成果的路径
2. **阶段二：逐步替换为 SM100 原生代码**（tcgen05、TMEM、UMMA）——每次替换一小块，立即编译验证
3. **阶段三：性能优化**（tile size 调优、TMEM 复用、pipeline 优化）——只有正确性 PASS 后才考虑

### 编译报错处理规则

编译报错是**最常见的**阻塞。处理规则：

1. **仔细阅读完整的 ninja 输出**，定位到具体的 `.cu` / `.hpp` 文件和行号
2. **不要猜测**——先 `Read` 报错涉及的源文件，理解上下文
3. **每次只修一个错误**，然后重新编译确认
4. **如果同一个错误修了 3 次还没解决**，退一步：
   - 用 `Grep` 在 `3rdparty/cutlass/examples/` 中搜索同类 API 的正确用法
   - `Read` 对应的 CUTLASS 头文件理解 API 签名和模板参数
   - 考虑是否走了错误的路径，需要回退到上一个 commit 换方案
   - 用 `WebSearch` 搜索 CUTLASS GitHub issues 或文档
5. **如果整个方向卡死（5+ 次无进展）**，果断回退：
   - `git stash` 或 `git checkout` 回到上一个能工作的状态
   - 重新审视策略，选择不同的实现路径

### 远程执行说明

- **所有编译和运行都在 Modal B200 GPU 上远程执行**
- 本地没有 GPU，不能本地编译/运行
- 每次 `modal run` 会上传整个项目目录，在远端 JIT 编译
- 编译时间约 2-5 分钟，耐心等待完整输出
- **`modal run` 的输出包含所有编译和运行日志**——这是你唯一的反馈来源，必须仔细阅读每一行

---

## 第零步：理解构建链路

在动手之前，必须理解代码从编辑到运行的完整路径：

```
你编辑本地文件
    ↓
modal run run_on_modal.py --which bench
    ↓ (上传到 Modal B200)
bench.py → cuda_kernel_run() → gdn_prefill.py → build.py (JIT 编译)
    ↓
build.py:
    1. Jinja2 模板 (csrc/gdn_prefill_sm90_kernel_inst.jinja) → 生成 .cu 文件
    2. 静态源文件 (csrc/gdn_prefill_launcher.cu, csrc/prefill_kernel_delta_rule_sm90.cu) → 复制
    3. ninja 编译所有 .cu → .so
    4. tvm_ffi.load_module(.so) → Python 可调用
    ↓
bench.py: test_correctness() → 对比 baseline_run() vs cuda_kernel_run()
bench.py: benchmark() → 打印性能数据
```

### 关键文件角色

| 文件 | 角色 | 你需要修改吗 |
|------|------|-------------|
| `build.py` | JIT 编译系统：gencode 标志、源文件列表、include 路径 | **是** — 修改 gencode 和源文件列表 |
| `csrc/gdn_prefill_launcher.cu` | TVM-FFI 入口 → dtype dispatch → arch dispatch | **是** — 添加 SM100 dispatch 分支 |
| `csrc/prefill_kernel_delta_rule_sm90.cu` | SM90 的 bool dispatch (is_gva/beta/alpha/state) | 可能需要 SM100 版本 |
| `csrc/gdn_prefill_sm90_kernel_inst.jinja` | Jinja 模板生成 explicit instantiation | 可能需要 SM100 版本 |
| `csrc/flat_prefill_kernel_delta_rule_sm90_extern.inc` | extern template 声明 | 可能需要 SM100 版本 |
| `include/flashinfer/flat/prefill/prefill_kernel.hpp` | launch 函数声明 | **是** — 添加 SM100 声明 |
| `include/flashinfer/flat/prefill/prefill_kernel_delta_rule_sm90.cuh` | SM90 kernel 实例化 | 参考，SM100 需要新文件 |
| `include/flashinfer/flat/hopper/...` | SM90 内核实现 | **不改** — 作为参考 |
| `bench.py` | 正确性测试 + benchmark | **不改** |
| `run_on_modal.py` | Modal 部署脚本 | **不改**（除非需要调试） |
| `gdn_prefill.py` | Python API 层 | **不改** |

---

## 第一步（阶段一）：让 SM90 代码在 B200 上跑通

**目标**：不改内核逻辑，只修编译配置，让 SM90 kernel 在 B200 (SM100) 上正确运行。

### 1.1 修复 gencode

当前 `build.py` 第 187 行：
```python
"-gencode=arch=compute_100a,code=sm_100a",
```
问题：SM90 内核使用了 `tensormap_replace_global_dim` 等 SM90a 专有 TMA intrinsic，这些在 `compute_100a` PTX 中不存在。

**修复**：改为用 SM90a 虚拟架构生成 PTX，编译到 SM100a 机器码：
```python
"-gencode=arch=compute_90a,code=sm_100a",
```

### 1.2 验证

```bash
modal run run_on_modal.py --which bench
```

**期望结果**：
- 编译成功（4/4 ninja steps 完成）
- Correctness test: `PASS`（max_abs_err < 1.0）
- Benchmark 表格打印

**如果失败**：仔细阅读报错信息。常见问题：
- 其他编译错误 → 逐个修复
- 运行时 CUDA error → 可能是 SM90 intrinsic 在 B200 上行为不同
- 正确性 FAIL → SM90 kernel 在 B200 上的数值行为可能有微小差异

### 1.3 提交

```bash
git add -A && git commit -m "[sm100-phase1] SM90 kernel running on B200 via compute_90a"
```

---

## 第二步（阶段二）：创建 SM100 原生内核骨架

**目标**：创建 SM100 原生的 kernel 文件，用 tcgen05/UMMA 替换 WGMMA。

### 2.1 创建新文件

```
include/flashinfer/flat/blackwell/
  kernel/sm100_gdn_kernel_tma_warpspecialized.hpp    ← 内核入口 operator()
  kernel/sm100_gdn_kernel_builder.hpp                ← 类型组装
  collective/sm100_gdn_mainloop.hpp                  ← 主循环
include/flashinfer/flat/prefill/
  prefill_kernel_delta_rule_sm100.cuh                ← launch 函数
csrc/
  prefill_kernel_delta_rule_sm100.cu                 ← dispatch
  gdn_prefill_sm100_kernel_inst.jinja                ← Jinja 模板
  flat_prefill_kernel_delta_rule_sm100_extern.inc    ← extern 声明
```

### 2.2 修改 build.py

在 `_generate_kernel_instances()` 中：
- 添加 SM100 Jinja 模板的渲染
- 添加 SM100 静态源文件的复制
- 在 `cuda_cflags` 中添加 SM100 宏定义

在 gencode 中：
```python
"-gencode=arch=compute_90a,code=sm_90a",     # SM90 原生
"-gencode=arch=compute_100a,code=sm_100a",   # SM100 原生
```

### 2.3 修改 launcher dispatch

在 `csrc/gdn_prefill_launcher.cu` 中：
```cpp
if (device_major >= 10) {
    // SM100 原生路径
    flat::launch_delta_rule_prefill_kernel<cutlass::arch::Sm100, DType, DType, float>(...);
} else if (device_major >= 9) {
    // SM90 路径 (保留)
    flat::launch_delta_rule_prefill_kernel<cutlass::arch::Sm90, DType, DType, float>(...);
}
```

### 2.4 从最小可编译代码开始

**不要**一次性写完所有内核代码。从一个能编译的空壳开始：

```cpp
// sm100_gdn_kernel_builder.hpp — 最小版本
namespace flat::kernel {
template <class Element, ...>
struct Sm100GdnBuilder {
  using ArchTag = cutlass::arch::Sm100;
  // TODO: 定义 TiledMma, SMEM layouts, etc.
  // 暂时复用 SM90 的实现，或者先定义空结构
};
}
```

然后逐步填充：每添加一个组件就编译一次确认。

---

## 第三步：SM100 MMA 类型定义

### 3.1 定义所有 TiledMma

参考 `3rdparty/cutlass/examples/112_blackwell_ssd/kernel/sm100_ssd_kernel_builder.hpp` 中的模式。

GDN 需要 8 个 MMA，对应的 SM100 类型：

```cpp
// --- Intra-chunk MMA (SMEM × SMEM) ---

// A1: QK^T = Q·K^T, Tile (64, 64, 128)
using TiledMmaQK = decltype(detail::sm100_make_1sm_trivial_tiled_mma<
    Element, Element, float,
    Shape<_64, _64, _128>, ClusterShape,
    UMMA::Major::MN, UMMA::Major::MN>());

// A2: KK^T = K·K^T, Tile (64, 64, 128)
using TiledMmaKK = decltype(detail::sm100_make_1sm_trivial_tiled_mma<
    Element, Element, float,
    Shape<_64, _64, _128>, ClusterShape,
    UMMA::Major::MN, UMMA::Major::MN>());

// --- Inter-chunk MMA (TMEM × SMEM, 状态相关) ---

// C1: O₁ = S·Q^T, Tile (128, 64, 128), S 从 TMEM
using TiledMmaO1 = decltype(detail::sm100_make_1sm_ts_trivial_tiled_mma<
    Element, Element, float,
    Shape<_128, _64, _128>, ClusterShape,
    UMMA::Major::K, UMMA::Major::K>());

// ... 其余类似
```

**编译检查**：每定义一批 MMA 类型后就编译，确认模板实例化没有问题。

### 3.2 定义 SMEM Layout

```cpp
// 参考 SSD builder 的 SMEM layout 构造
using SmemLayoutAtomQ = decltype(
    cutlass::gemm::collective::detail::sm100_smem_selector<
        UMMA::Major::K, Element, BlockTileQ_M, BlockTileQ_K>());

using SmemLayoutQ = decltype(UMMA::tile_to_mma_shape(
    SmemLayoutAtomQ{},
    append(MmaShapeQ{}, Int<StagesQ>{}),
    Step<_2,_1,_3>{}));
```

### 3.3 定义 TMEM Layout

```cpp
// TMEM layout 定义（用于 ts MMA 的 A 操作数，如状态 S）
using TmemLayoutAtomS = decltype(
    cutlass::gemm::collective::detail::sm100_smem_selector<
        UMMA::Major::K, Element, BlockTileS_M, BlockTileS_K>());
```

---

## 第四步：TMEM 分配和 Pipeline

### 4.1 TMEM 分配

参考 SSD example 的模式，分配所有 TMEM 列并手动管理偏移：

```cpp
// 在 SharedStorage 中
uint32_t tmem_base_ptr;

// 在 operator() 中
TmemAllocator tmem_allocator{};
tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns, &storage.tmem_base_ptr);

// TMEM 偏移规划 — 根据各 MMA 累加器的实际大小计算
static constexpr uint32_t tmem_QK_acc  = 0;
static constexpr uint32_t tmem_KK_acc  = tmem_QK_acc + /* QK acc columns */;
// ...
```

### 4.2 Pipeline 定义

```cpp
// TMA 加载 pipeline
using PipelineQ = cutlass::PipelineTmaMultiConsumersAsync<StagesQ, ClusterShape, AtomThrShape>;
using PipelineK = cutlass::PipelineTmaMultiConsumersAsync<StagesK, ClusterShape, AtomThrShape>;
using PipelineV = cutlass::PipelineTmaMultiConsumersAsync<StagesV, ClusterShape, AtomThrShape>;

// MMA→后处理 pipeline
using PipelineIntra = cutlass::PipelineUmmaAsync<1, AtomThrShape>;
using PipelineInter = cutlass::PipelineUmmaAsync<1, AtomThrShape>;
```

---

## 第五步：实现主循环

### 5.1 Warp 角色分配

```cpp
enum class WarpRole : int32_t {
    MMAInter  = 0,   // 状态相关 MMA (1 warp)
    MMAIntra  = 1,   // Chunk 内 MMA (1 warp)
    DMA0      = 2,   // TMA 加载 Q/K/alpha (1 warp)
    DMA1      = 3,   // TMA 加载 V/beta (1 warp)
    PreInter  = 4,   // 状态后处理 (1 warp group = 4 warps)
    PreIntra  = 8,   // 辅助后处理 (1 warp group = 4 warps)
};
```

### 5.2 主循环结构

```cpp
if (role == DMA0) {
    // TMA load Q, K, alpha 循环
}
else if (role == DMA1) {
    // TMA load V, beta 循环
}
else if (role == MMAIntra) {
    for each tile:
        for each chunk:
            // QK^T = Q·K^T
            // KK^T = K·K^T
}
else if (role == MMAInter) {
    for each tile:
        for each chunk:
            // O₁ = S·Q^T
            // SK = S·K^T
            // S += NewV'·K
}
else if (role == PreIntra) {
    for each tile:
        for each chunk:
            // 从 TMEM 读 QK/KK 累加器
            // α/β 融合, 因果 mask
            // 三角求逆 T
            // β 融合到 T
            // 写回 SMEM
}
else if (role == PreInter) {
    for each tile:
        for each chunk:
            // 从 TMEM 读 O₁/SK
            // α·scale 缩放
            // ΔV = V^T - SK
            // State decay + update
            // Output epilogue
}
```

---

## 第六步：集成与最终验证

### 6.1 完整编译

确保所有新文件都在 `build.py` 的源文件列表中。

### 6.2 运行测试

```bash
modal run run_on_modal.py --which bench
```

### 6.3 正确性检查

验收标准（与 bench.py 中的 baseline_run 对比）：
- `Output max_abs_err < 1.0`
- `State max_abs_err < 1.0`
- 状态: `PASS`

### 6.4 提交

```bash
git add -A && git commit -m "[sm100] Native SM100 GDN kernel passing correctness test"
```

---

## SM90→SM100 架构差异速查表

| 特性 | SM90 (Hopper) | SM100 (Blackwell) | 影响 |
|------|--------------|-------------------|------|
| **Tensor Core MMA** | WGMMA (wgmma.mma_async) | tcgen05 (UMMA) — 2× 吞吐 | MMA 类型全部替换 |
| **累加器存储** | Register File | **TMEM** (Tensor Memory) | 累加器分配/读写完全不同 |
| **Warp Specialization** | WarpGroup (4 warp = 128 thread) | **1 Warp (32 thread)** 驱动 MMA | 线程角色更细粒度 |
| **TMA API** | `make_tma_copy(SM90_TMA_LOAD{}, ...)` | `make_tma_atom_A_sm100<E>(SM90_TMA_LOAD{}, ...)` | 函数名变更 |
| **Pipeline** | `PipelineTmaAsync` | `PipelineTmaMultiConsumersAsync` + `PipelineUmmaAsync` | 类型替换 |
| **SMEM Layout** | `ss_smem_selector` (GMMA::Major) | `sm100_smem_selector` (UMMA::Major) | 构造函数变更 |
| **Barrier 释放** | `consumer_release` | `consumer_release_from_umma` / `consumer_release_from_threads` | 区分来源 |
| **TMEM fence** | 无 | `fence_view_async_tmem_load()` / `fence_view_async_tmem_store()` | 必须添加 |

---

## SM90 GDN 内核架构速查

### Warp Group 角色 (SM90, 4 WG = 512 threads)

```
WG0 (128 threads): LdSt  — TMA load/store
WG1 (128 threads): Math  — 主计算 (O₁, SK, NewV, O₂, State)
WG2 (128 threads): Math  — 与 WG1 协作
WG3 (128 threads): MathA — 辅助 (QK^T, KK^T, 三角求逆)
```

### 8 步 MMA

| 步骤 | 公式 | Tile (M,N,K) | SM90 执行者 |
|------|------|-------------|------------|
| A1 | QK^T = Q·K^T | (64,64,128) | WG3 |
| A2 | KK^T = K·K^T | (64,64,128) | WG3 |
| A6 | T = inv(I+lower(KK)) | 64×64 SMEM | WG3 |
| C1 | O₁ = S·Q^T | (128,64,128) | WG1+2 |
| C3 | SK = S·K^T | (128,64,128) | WG1+2 |
| C6 | NewV = ΔV·T^T | (128,64,64) | WG1+2 |
| C7 | O₂ = NewV·QK^T | (128,64,64) | WG1+2 |
| C11 | S += NewV'·K | (128,128,64) | WG1+2 |

### TileShape

```cpp
using TileShape = Shape<_64, _64, _128>;  // (BlkSeqQ, BlkSeqKV, HeadSize)
```

---

## SM100 关键 API 代码片段

### MMA 类型构造

```cpp
// SMEM × SMEM (用于 QK^T, KK^T)
using TiledMma_SS = decltype(
    cutlass::gemm::collective::detail::sm100_make_1sm_trivial_tiled_mma<
        Element, Element, float,
        TileShape_MNK, Shape<_1,_1,_1>,
        cute::UMMA::Major::MN, cute::UMMA::Major::MN>());

// TMEM × SMEM (用于 O₁=S·Q^T, SK=S·K^T, S+=NewV'·K)
using TiledMma_TS = decltype(
    cutlass::gemm::collective::detail::sm100_make_1sm_ts_trivial_tiled_mma<
        Element, Element, float,
        TileShape_MNK, Shape<_1,_1,_1>,
        cute::UMMA::Major::K, cute::UMMA::Major::K>());
```

### TMEM 分配

```cpp
using TmemAllocator = cute::TMEM::Allocator1Sm;
TmemAllocator tmem_allocator{};
tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns, &storage.tmem_base_ptr);
// 分配到的 base 指针在 storage.tmem_base_ptr 中，所有 warp 可见
```

### TMEM 累加器创建

```cpp
auto acc_shape = partition_shape_C(TiledMma{}, take<0,2>(TileShape_MNK{}));
auto accumulator = TiledMma::make_fragment_C(append(acc_shape, Int<1>{}));
accumulator.data() = tmem_base_ptr + offset;  // 手动设置 TMEM 地址
```

### TMEM ↔ Register 数据搬运

```cpp
// TMEM → Register (读取累加器结果)
using CopyAtomT2R = SM100_TMEM_LOAD_16dp256b8x;
auto tiled_t2r = make_tmem_copy(CopyAtomT2R{}, tmem_tensor);
auto thr_t2r = tiled_t2r.get_slice(thread_idx);
auto src = thr_t2r.partition_S(tmem_tensor);
auto dst = thr_t2r.partition_D(smem_or_rmem_tensor);
copy(tiled_t2r, src, dst);
cutlass::arch::fence_view_async_tmem_load();

// Register → TMEM (写入操作数)
using CopyAtomR2T = SM100_TMEM_STORE_16dp128b16x;
auto tiled_r2t = make_tmem_copy(CopyAtomR2T{}, tmem_tensor);
copy(tiled_r2t, src_rmem, dst_tmem);
cutlass::arch::fence_view_async_tmem_store();
```

### TMA 创建

```cpp
// 作为 MMA 的 A 操作数加载
auto tma_A = make_tma_atom_A_sm100<Element>(
    cute::SM90_TMA_LOAD{},
    gmem_tensor,
    smem_layout_one_stage,
    TileShape{}, TiledMma{}, ClusterLayout_VMNK{});

// 作为 MMA 的 B 操作数加载
auto tma_B = make_tma_atom_B_sm100<Element>(
    cute::SM90_TMA_LOAD{},
    gmem_tensor,
    smem_layout_one_stage,
    TileShape{}, TiledMma{}, ClusterLayout_VMNK{});
```

### Pipeline 使用

```cpp
// TMA pipeline
using TmaPipeline = cutlass::PipelineTmaMultiConsumersAsync<Stages, ClusterShape, AtomThrShape>;

// UMMA pipeline (MMA→后处理)
using UmmaPipeline = cutlass::PipelineUmmaAsync<1, AtomThrShape>;

// MMA warp 的 MMA 执行
tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;  // 第一次清零
for (int k = 0; k < K_tiles; ++k) {
    cute::gemm(tiled_mma, A(_,_,k,stage), B(_,_,k,stage), accumulator);
    tiled_mma.accumulate_ = UMMA::ScaleOut::One;  // 后续累加
}

// Consumer 释放 SMEM
pipeline.consumer_release_from_umma(state);    // MMA 读过的操作数
pipeline.consumer_release_from_threads(state);  // 线程直接读过的
```

### SMEM Layout

```cpp
using SmemLayoutAtom = decltype(
    cutlass::gemm::collective::detail::sm100_smem_selector<
        cute::UMMA::Major::MN, Element, TileM, TileN>());

using SmemLayout = decltype(UMMA::tile_to_mma_shape(
    SmemLayoutAtom{},
    append(MmaShape{}, Int<NumStages>{}),
    Step<_2,_1,_3>{}));
```

---

## 关键参考文件索引

### SM100 CUTLASS Examples（最重要）

| 文件 | 内容 |
|------|------|
| `3rdparty/cutlass/examples/112_blackwell_ssd/kernel/sm100_ssd_kernel_tma_warpspecialized.hpp` | **最接近 GDN 的 SM100 内核**：状态递推 + chunk 内矩阵乘 |
| `3rdparty/cutlass/examples/112_blackwell_ssd/kernel/sm100_ssd_kernel_builder.hpp` | SM100 MMA/Layout 类型构造模板 |
| `3rdparty/cutlass/examples/112_blackwell_ssd/collective/sm100_ssd_gemm_tma_warpspecialized.hpp` | SM100 TMA + MMA + Pipeline 完整用法 |
| `3rdparty/cutlass/examples/77_blackwell_fmha/kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp` | SM100 FMHA：Warp 角色分配参考 |
| `3rdparty/cutlass/examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp` | SM100 FMHA mainloop 实现 |

### 现有 SM90 GDN 内核

| 文件 | 内容 |
|------|------|
| `include/flashinfer/flat/hopper/collective/flat_collective_tma_warpspecialized_delta_rule.hpp` | SM90 主循环（所有 MMA + 后处理逻辑） |
| `include/flashinfer/flat/hopper/kernel/flat_kernel_tma_warpspecialized_delta_rule.hpp` | SM90 内核入口 operator() |
| `include/flashinfer/flat/hopper/kernel/flat_kernel_builder_delta_rule.hpp` | SM90 类型组装 |
| `include/flashinfer/flat/prefill/prefill_kernel_delta_rule_sm90.cuh` | SM90 launch 函数 |

### 数学参考

| 文件 | 内容 |
|------|------|
| `docs/cta_math_formulas.md` | 完整数学公式 + 代码映射 |
| `docs/overview.md` | 文件层次导读 |

### CUTLASS 基础设施

| 文件 | 内容 |
|------|------|
| `3rdparty/cutlass/include/cutlass/gemm/collective/builders/sm100_umma_builder.inl` | SM100 MMA builder 实现 |
| `3rdparty/cutlass/include/cutlass/pipeline/sm100_pipeline.hpp` | SM100 pipeline 类型 |
| `3rdparty/cutlass/include/cute/arch/tmem_allocator_sm100.hpp` | TMEM 分配器 |

---

## 常见陷阱

1. **WGMMA 在 SM100 上不可用** — Hopper WGMMA 指令不兼容 Blackwell。必须全部替换为 tcgen05/UMMA。

2. **累加器在 TMEM 而非寄存器** — 对累加器的标量操作（α 缩放、mask）需要 TMEM→RMEM→TMEM 回路。

3. **Pipeline release 区分来源** — `consumer_release_from_umma()` vs `consumer_release_from_threads()`。混用会导致死锁或数据竞争。

4. **TMEM 容量有限** — 占满所有列 (`Sm100TmemCapacityColumns`)，手动管理偏移。如果 8 个 MMA 累加器总量超限，需要时序复用。

5. **fence 不可遗漏**：
   - TMEM load 后: `fence_view_async_tmem_load()`
   - TMEM store 后: `fence_view_async_tmem_store()`
   - SMEM 写后被其他 warp 读: `fence_view_async_shared()`

6. **gencode 兼容性** — SM90 intrinsic (如 `tensormap_replace_global_dim`) 需要 `compute_90a` 虚拟架构。纯 SM100 代码用 `compute_100a`。

7. **ClusterShape** — 从 `Shape<_1,_1,_1>` 开始，确认正确后再尝试更大 cluster。

8. **三角矩阵求逆 (CollectiveInverse)** — 纯 SMEM 运算，不用改 MMA，但需要适配新的 warp/thread 分配。

---

## 自主决策指南

当你遇到需要决策的情况时，**不要问用户**，按以下规则自行决定：

| 情况 | 决策规则 |
|------|---------|
| **阶段一 gencode fix 就能跑通** | 直接提交，不必急着做阶段二。先有一个 working baseline。 |
| **SM100 原生内核 vs SM90 兼容模式** | 如果阶段一已经 PASS，阶段二是可选的优化。时间充裕再做。 |
| **多种 MMA tile shape 可选** | 先用与 SM90 相同的 tile shape，确保正确性。之后再调优。 |
| **TMEM 容量不够放所有累加器** | 时序复用：先算 Intra MMA（QK/KK），处理完释放 TMEM，再算 Inter MMA。 |
| **某个 CUTLASS API 不确定用法** | 在 `3rdparty/cutlass/examples/` 中 Grep 搜索用法示例。如果找不到，读头文件注释。 |
| **build.py 需要大幅修改 vs 小改** | 倾向小改。build.py 已经能工作（除了 gencode），改动越少越不容易引入新问题。 |
| **新建文件 vs 修改现有文件** | SM100 内核代码新建文件（不破坏 SM90）。build/launcher 层修改现有文件（添加分支）。 |
| **遇到奇怪的运行时错误** | 先检查最简单的可能：指针为空、shape 不对、cu_seqlens 越界。用 print 调试。 |
| **正确性勉强 PASS（error 接近 1.0）** | 先提交，再分析误差来源。可能是数值精度差异而非逻辑 bug。 |
| **要不要重构现有代码** | 不要。只做必要的修改，不做"顺手改进"。每一行改动都是潜在的新 bug。 |
| **编译太慢，要不要优化编译** | 可以在 build.py 中设置 `MAX_JOBS` 环境变量或 `--threads` 提高并行度，但不要在这上面花太多时间。 |
| **是否需要 NCU profiling** | 阶段一和阶段二都不需要。只有阶段三性能优化时才用 `--which ncu`。 |
