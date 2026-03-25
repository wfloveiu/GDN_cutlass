# include/flashinfer/flat/ 目录文件总览

整个 `flat/` 目录实现了 Gated Delta Rule 的 Hopper (SM90) GPU kernel。
按**架构层级**从上到下组织：

```
flat/
├── hopper/
│   ├── device/          ← 最外层：kernel launch 包装
│   ├── kernel/          ← 中间层：kernel 定义、调度、构建
│   └── collective/      ← 最内层：数据搬运、MMA 计算的具体实现
├── ampere/
│   └── collective/      ← Ampere 架构复用的组件
├── prefill/             ← 入口层：连接 csrc/ 和 hopper/
└── (公共辅助文件)
```

---

## 一、hopper/device/ — 设备级 Launch 包装

### `device_universal.hpp`

| 项 | 说明 |
|---|---|
| **类** | `cutlass::device::Universal<Kernel>` |
| **作用** | CUTLASS 风格的设备级包装，提供标准三步接口 |
| **核心接口** | `can_implement()` → `initialize()` → `run()` |
| **关键细节** | |
| - `initialize()` | 转换 Arguments→Params，设置 dynamic shared memory 大小，只初始化一次 |
| - `run()` | SM90 用 `ClusterLauncher::launch()`，老架构用 `<<<>>>` |
| - `get_workspace_size()` | 透传给 Kernel |
| **调用者** | `prefill_kernel_delta_rule_sm90.cuh` 中的 `op.run(stream)` |

---

## 二、hopper/kernel/ — Kernel 层

### `flat_options.hpp` — 编译期选项系统

| 项 | 说明 |
|---|---|
| **作用** | 定义 Tag 枚举 + `Option<Tag, Value>` 键值对 + 类型级 tuple 操作 |
| **核心类型** | |
| - `Tag` 枚举 | `kIsDeltaRule, kIsGVA, kNeedsAlpha, kNeedsBeta, kInitStateFromInput, ...` |
| - `Option<Tag, Value>` | 一个编译期键值对 |
| - `DefaultOptions` | `std::tuple<>` 空选项包 |
| - `add_option()` | 往 tuple 追加一个 Option |
| - `find_option_t<Tag, Default, Options>` | 从 tuple 中查找 Tag 对应的 Value，找不到返回 Default |
| **设计思想** | 类似编译期的 `std::map<Tag, bool>`，驱动整个 kernel 的条件编译 |

### `flat_tile_scheduler.hpp` — CTA 任务调度

| 项 | 说明 |
|---|---|
| **类** | `IndividualTileScheduler<GroupingTag>` |
| **作用** | 从 `blockIdx.x` 映射到 `(seq_idx, q_head, v_head, tok_offset, seq_len)` |
| **GroupingTag** | `GQATag`（按 q_head 分 CTA）或 `GVATag`（按 v_head 分 CTA） |
| **Grid 大小** | `num_seqs × max(num_q_heads, num_v_heads)` |
| **调度模式** | 一次性——每个 CTA 只做一个 (seq, head) 就退出 |
| **WorkDesc** | CTA 的工作描述符，包含 seq/head 索引和序列长度 |

### `flat_kernel_builder_delta_rule.hpp` — Kernel 构建器

| 项 | 说明 |
|---|---|
| **类** | `FlatBuilderDeltaRule<Element, ..., Options>` |
| **作用** | 根据 Options 选择 CollectiveMainloop + TileScheduler，拼出完整 Kernel 类型 |
| **输入** | 数据类型、TileShape、Layout、Scheduler 策略、Options |
| **输出** | `::Kernel` = `FlatKernelTmaWarpSpecializedDeltaRule<Mainloop, Scheduler, Options>` |
| **选择逻辑** | `kIsGVA` → 决定 `GVATag/GQATag`；`Cooperative` dispatch → 选择 TMA Warp Specialized |
| **设计** | 只做"组装"，不含任何计算逻辑 |

### `flat_kernel_tma_warpspecialized_delta_rule.hpp` — GPU Kernel 顶层

| 项 | 说明 |
|---|---|
| **类** | `FlatKernelTmaWarpSpecializedDeltaRule<Mainloop, Scheduler, Options>` |
| **作用** | `operator()` 是 GPU kernel 入口——分配 4 个 WG 的角色，初始化 8 条 pipeline，进入主循环 |
| **4 个 WG** | WG0(LdSt): 4 warp 各管一路数据搬运；WG1+WG2(Math): 状态 MMA；WG3(MathA): 辅助 MMA |
| **寄存器分配** | `get_register_requirements()` 计算每个 WG 的寄存器配额，`warpgroup_reg_alloc/dealloc` 动态调整 |
| **Pipeline** | 8 条 async pipeline (Q/K/V/O/QK/KK/Alpha/Beta)，Producer-Consumer 同步 |
| **关键特性** | Options 中 `NeedsAlpha/NeedsBeta = false` 时，pipeline 类型退化为 `Unused`，`if constexpr` 消除全部相关代码 |

---

## 三、hopper/collective/ — 具体实现层

### `flat_collective_tma_warpspecialized_delta_rule.hpp` — CollectiveMainloop（最大最核心的文件）

| 项 | 说明 |
|---|---|
| **类** | `FlatMainloopTmaWarpSpecializedDeltaRule<Element, ..., Options>` |
| **作用** | 定义所有 MMA 类型、SMEM layout、pipeline 类型，实现 4 个核心函数 |
| **核心函数** | |
| - `load_qkv()` | WG0.Warp0 调用：TMA 加载 Q/K/V 到 SMEM |
| - `load_alpha()` | WG0.Warp3 调用：加载 α + 预处理 (log-cumsum → cumprod) |
| - `load_beta()` | WG0.Warp2 调用：加载 β |
| - `store()` | WG0.Warp1 调用：TMA 写出 O |
| - `compute()` | WG1+WG2 调用：delta rule 主计算 (O₁=S·Q, SK=S·K, NewV, O₂=QK·NewV, S 更新) |
| - `compute_aux()` | WG3 调用：辅助计算 (QK^T, KK^T, α/β 融合, 三角求逆) |
| **6 种 TiledMma** | MmaQK, MmaKK (在 aux), MmaSK, MmaKV, MmaO1, MmaO2, MmaNewV (在 compute) |
| **AlphaProcessor** | 加载时预处理 α 为 3 路：cumsum_log, cumprod, cumprod×scale |
| **CollectiveInverse** | 在 SMEM 上原地计算 inv(I + strict_lower(KK^T)) |
| **约 1240 行** | 整个 kernel 最复杂的文件 |

### `flat_collective_load.hpp` — TMA 加载

| 项 | 说明 |
|---|---|
| **类** | `CollectiveLoadTma<Kind, Pipeline, Element, SmemLayout, TMA>` |
| **作用** | 封装 Hopper TMA 异步加载（GMEM → SMEM） |
| **Kind** | `kQ, kK, kV`，决定从哪个 tensor 加载、用哪个 head 索引 |
| **接口** | `partition_SD()` 切分 src/dst，`step()` 执行一次 TMA copy |
| **关键特性** | 单 lane (elect_one) 发起 TMA，barrier 自动追踪字节数 |

### `flat_collective_store.hpp` — TMA 写出

| 项 | 说明 |
|---|---|
| **类** | `CollectiveStoreTma<TileShape, ClusterShape, ElementO, ..., Stages>` |
| **作用** | 封装 Hopper TMA 异步写出（SMEM → GMEM） |
| **尾部处理** | 序列长度不对齐 tile 时，动态创建新的 TMA descriptor（修改 global dim），避免越界写 |
| **workspace** | `get_workspace_size() = sizeof(TmaDescriptor) × sm_count`——每个 SM 一个备用 descriptor |
| **接口** | `partition_SD()` + `step()`，内部判断是用原始 TMA 还是尾部特化 TMA |

### `flat_common.hpp` — Hopper MMA 工具函数

| 项 | 说明 |
|---|---|
| **函数** | |
| - `gemm_zero_acc()` | 首次 MMA：设 accumulate=Zero 再调 gemm（等效 C = A×B） |
| - `gemm_reset_zero_acc()` | 多 k_block 循环：第一块 Zero，后续 One（等效 C = Σ A_k×B_k） |
| - `convert_to_gmma_rs()` | 把 SS-mode MMA atom 转换为 RS-mode（操作数 A 从寄存器读而非 SMEM） |
| - `make_acc_into_op()` | 把 MMA 累加器 fragment 重新解释为另一个 MMA 的操作数 A（含 FP8 的 shuffle 变换） |
| - `unstage_smem_layout()` | 从 multi-stage SMEM layout 中提取单 stage 的 layout |
| **设计** | 补充 CuTe 原生 API 不提供的 Hopper GMMA 特化操作 |

### `flat_named_barriers.hpp` — Named Barrier 定义

| 项 | 说明 |
|---|---|
| **类** | `FlatSharedNamedBarriers` |
| **作用** | 定义 kernel 共享的 named barrier ID 分配 |
| **Barrier ID** | 0=AllMmaSync, 1=AllLdStSync, 2=MmaCooperativeStore, 3=reserved |
| **扩展** | `DeltaRuleNamedBarriers` 继承它，追加 KKLaunched 和 AuxMath |

---

## 四、ampere/collective/ — Ampere 架构组件（被 Hopper 复用）

### `flat_collective_inverse.hpp` — 三角矩阵求逆

| 项 | 说明 |
|---|---|
| **类** | `CollectiveInverse<InverseType, HasDiag, IsRowMajor>` |
| **作用** | 在 SMEM 上原地计算 `inv(I + strict_lower_triangular(M))`，返回 T |
| **算法** | 分块三角求逆，利用 `(I+L)^{-1} = I - L + L² - L³ + ...` 的有限级数（因为 L 是严格下三角） |
| **使用者** | `compute_aux()` 中的 `kk_store_and_inv()` |

### `flat_collective_load.hpp` (ampere) — 向量加载

| 项 | 说明 |
|---|---|
| **类** | `CollectiveLoadVector<Kind, Pipeline, GmemElement, ..., Processor>` |
| **作用** | 从 global memory 加载一维向量（α, β）到 SMEM，支持自定义后处理 Processor |
| **Processor** | α 用 `AlphaProcessor`（warp-level prefix sum 计算 cumsum_log/cumprod）；β 用 `Unused`（无后处理） |
| **OOB 处理** | 超出序列长度的元素填充 `oob_value`（α 默认 1.0, β 默认 0.0） |

---

## 五、公共辅助文件

### `common.hpp`
宏定义：`CHECK()`, `CUDA_CHECK()`，引入 debug.hpp

### `debug.hpp`
条件编译的 printf 宏：`DPRINTF`, `DPRINTF0_W`, `DPRINTF0_WG`（只在 `FLAT_DEBUG_PRINT` 启用时生效）

### `math_order_barrier.hpp`
**类 `OrderedNamedBarriers<UseReservedNB, WGIdToNBIdMapping...>`**
- 用 Hopper Named Barrier 实现多 WG 的**有序执行**
- `ordered_or_wait(wg_idx)`: 等到轮到自己
- `notify_next_blocked(wg_idx)`: 通知下一个 WG 可以开始
- 保证 WG0 → WG1 → WG0 → WG1 的严格交替，用于 Math0/Math1 对共享状态 S 的互斥访问

### `unused.hpp`
**类 `Unused`** — 万能占位符，接受任意构造参数和赋值，用于 `NeedsAlpha=false` 时替代 Pipeline/PipelineState/Params 类型

### `type_traits.hpp`
`map_to_cutlass_t<T>`: CUDA 原生类型 → CUTLASS 类型映射 (`half` → `cutlass::half_t`, `nv_bfloat16` → `cutlass::bfloat16_t`)

### `cute_ext.hpp`
CuTe 扩展工具：`select_layout`, `select_tensor`, `alignment_for_swizzle` 等 layout 操作辅助函数

### `math.hpp`
数学工具函数

---

## 文件依赖关系图

```
csrc/gdn_prefill_launcher.cu
  └─ prefill/prefill_kernel.hpp (声明)
  └─ prefill/prefill_kernel_delta_rule_sm90.cuh (launch_..._gbai 实现)
       └─ hopper/kernel/flat_kernel_builder_delta_rule.hpp (FlatBuilderDeltaRule)
            ├─ hopper/kernel/flat_options.hpp (Tag, Option, find_option_t)
            ├─ hopper/kernel/flat_tile_scheduler.hpp (IndividualTileScheduler)
            ├─ hopper/kernel/flat_kernel_tma_warpspecialized_delta_rule.hpp (operator() 入口)
            │    ├─ math_order_barrier.hpp (OrderedNamedBarriers)
            │    └─ unused.hpp (Unused)
            └─ hopper/collective/flat_collective_tma_warpspecialized_delta_rule.hpp (核心计算)
                 ├─ hopper/collective/flat_collective_load.hpp (TMA 加载 Q/K/V)
                 ├─ hopper/collective/flat_collective_store.hpp (TMA 写出 O)
                 ├─ hopper/collective/flat_common.hpp (gemm_zero_acc, convert_to_gmma_rs, ...)
                 ├─ hopper/collective/flat_named_barriers.hpp (barrier ID 分配)
                 ├─ ampere/collective/flat_collective_inverse.hpp (三角矩阵求逆)
                 └─ ampere/collective/flat_collective_load.hpp (向量加载 α/β)
```

---

## 一句话速查表

| 文件 | 一句话 |
|------|--------|
| `device_universal.hpp` | 把 Kernel 包成 `can_implement → initialize → run` 三步接口 |
| `flat_options.hpp` | 编译期 Tag→Value 键值对系统，驱动条件编译 |
| `flat_tile_scheduler.hpp` | blockIdx.x → (seq, head) 映射，一个 CTA 一个任务 |
| `flat_kernel_builder_delta_rule.hpp` | 读 Options，拼出 Mainloop + Scheduler → 完整 Kernel 类型 |
| `flat_kernel_tma_warpspecialized_*.hpp` | GPU kernel 入口：4 WG 分工 + 8 条 pipeline + 寄存器分配 |
| `flat_collective_tma_warpspecialized_*.hpp` | 核心计算：6 种 MMA、alpha 预处理、delta rule 递推、三角求逆 |
| `flat_collective_load.hpp` (hopper) | TMA 异步加载 Q/K/V 到 SMEM |
| `flat_collective_store.hpp` | TMA 异步写出 O，含尾部 descriptor 动态修改 |
| `flat_common.hpp` (hopper) | gemm_zero_acc、RS-mode 转换、累加器→操作数重解释 |
| `flat_named_barriers.hpp` | Named barrier ID 分配 |
| `flat_collective_inverse.hpp` | SMEM 上原地三角矩阵求逆 |
| `flat_collective_load.hpp` (ampere) | 向量加载 α/β + warp-level prefix sum 预处理 |
| `math_order_barrier.hpp` | WG 间有序执行 barrier (Math0 ↔ Math1 交替) |
| `unused.hpp` | 万能占位符，禁用功能时消除代码 |
| `common.hpp` | CHECK/CUDA_CHECK 宏 |
| `type_traits.hpp` | CUDA→CUTLASS 类型映射 |
| `cute_ext.hpp` | CuTe layout 操作扩展 |
