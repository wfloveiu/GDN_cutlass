# flat_kernel_tma_warpspecialized_delta_rule.hpp 解析

**文件位置**: `include/flashinfer/flat/hopper/kernel/flat_kernel_tma_warpspecialized_delta_rule.hpp`
**角色**: GPU kernel 的顶层调度——定义 4 个 Warp Group 各自做什么

---

## 核心架构：4 个 Warp Group 协作

一个 threadblock 包含 4 个 Warp Group（每个 WG = 4 warps = 128 threads），共 512 threads：

```
┌──────────────────────────────────────────────────────────────────┐
│  Threadblock (512 threads)                                       │
│                                                                  │
│  WG0 (LdSt)  ──  数据搬运                                       │
│    ├─ Warp0: LoadQKV    TMA 加载 Q/K/V 到 shared memory         │
│    ├─ Warp1: StoreO     TMA 从 shared memory 写出 O 到 global   │
│    ├─ Warp2: LoadBeta   加载 β (update gate) 到 shared memory   │
│    └─ Warp3: LoadAlpha  加载 α (forget gate) 到 shared memory   │
│                                                                  │
│  WG1 (Math0) ──  状态 MMA (delta rule 主计算)                    │
│  WG2 (Math1) ──  状态 MMA (delta rule 主计算)                    │
│    └─ 两个 WG 协作完成: S 更新、Q·S 输出计算                      │
│                                                                  │
│  WG3 (MathA) ──  辅助 MMA                                       │
│    └─ 计算 QK^T、KK^T、融合 beta                                 │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## operator() 执行流程

### 第一阶段：身份识别 (L221-247)

```cpp
int warp_group_idx = cutlass::canonical_warp_group_idx();   // 0,1,2,3
auto warp_group_role = WarpGroupRole(warp_group_idx);       // LdSt/Math0/Math1/MathA

int warp_idx_in_wg = warp_idx % NumWarpsPerWarpGroup;      // 0,1,2,3 (WG 内)
auto ldst_warp_role = LdStWarpRole(warp_idx_in_wg);        // 仅 WG0 使用
```

每个线程通过 warp/wg 编号确定自己的角色。

### 第二阶段：Pipeline 角色分配 (L260-351)

8 条 pipeline，每个 WG 按角色认领 Producer 或 Consumer：

```
Pipeline         Producer(生产者)    Consumer(消费者)         数据流向
─────────────────────────────────────────────────────────────────────
Q  pipeline      WG0.Warp0          WG1 + WG2 + WG3        GMEM → SMEM → Math
K  pipeline      WG0.Warp0          WG1 + WG2 + WG3        GMEM → SMEM → Math
V  pipeline      WG0.Warp0          WG1 + WG2              GMEM → SMEM → Math
O  pipeline      WG1 + WG2          WG0.Warp1              Math → SMEM → GMEM
QK pipeline      WG3                WG1 + WG2              MathA → SMEM → Math0/1
KK pipeline      WG3                WG1 + WG2              MathA → SMEM → Math0/1
Alpha pipeline   WG0.Warp3          WG1 + WG2 + WG3        GMEM → SMEM → Math
Beta  pipeline   WG0.Warp2          WG3                     GMEM → SMEM → MathA
```

Pipeline 是 CUTLASS 的异步 Producer-Consumer 机制：
- Producer 写入 shared memory 后发信号
- Consumer 等到信号后才读取
- 避免竞态，实现 **计算和数据搬运重叠**

### 第三阶段：各 WG 进入自己的主循环 (L405-498)

#### WG0 (LdSt): 数据搬运

```cpp
if (warp_group_role == WarpGroupRole::LdSt) {
    cutlass::arch::warpgroup_reg_dealloc<LdStRegisterRequirement>();  // 释放多余寄存器
    if (LoadQKV)   → collective_mainloop.load_qkv(...)   // TMA 加载 Q/K/V
    if (LoadBeta)  → collective_mainloop.load_beta(...)   // 加载 β
    if (LoadAlpha) → collective_mainloop.load_alpha(...)  // 加载 α
    if (StoreO)    → collective_mainloop.store(...)       // TMA 写出 O
}
```

每个 warp 独立跑自己的加载/存储循环，互不干扰。

#### WG1 + WG2 (Math0 + Math1): Delta Rule 主计算

```cpp
if (warp_group_role == Math0 || warp_group_role == Math1) {
    cutlass::arch::warpgroup_reg_alloc<StateMmaRegisterRequirement>();  // 多分配寄存器
    collective_mainloop.compute(
        ..., q/k/v_pipeline, o_pipeline,      // 消费 Q/K/V，生产 O
        qk_pipeline, kk_pipeline,              // 消费 QK^T / KK^T (来自 MathA)
        alpha_pipeline,                        // 消费 α
        math_barriers, ...                     // 两个 WG 间的排序屏障
    );
}
```

两个 WG 协作完成 delta rule 的核心：
- **状态递推**: S_{t+1} = α·S_t + (k⊗v) 或 β 变体
- **输出计算**: O = Q·S

`math_barriers` (OrderedSequenceBarrier) 保证 WG1/WG2 按正确顺序更新共享状态。

#### WG3 (MathA): 辅助 MMA

```cpp
if (warp_group_role == WarpGroupRole::MathA) {
    cutlass::arch::warpgroup_reg_dealloc<AuxMmaRegisterRequirement>();
    collective_mainloop.compute_aux(
        ..., q/k_pipeline,                     // 消费 Q/K
        qk_pipeline, kk_pipeline,              // 生产 QK^T / KK^T
        alpha_pipeline, beta_pipeline, ...     // 消费 α / β
    );
}
```

预计算 QK^T 和 KK^T 矩阵，融合 beta gate，结果通过 pipeline 传给 Math0/Math1 使用。

---

## 寄存器分配策略

Hopper SM90 每个 SM 有 65536 个 32-bit 寄存器，4 个 WG 需要精细分配：

```cpp
get_register_requirements(MaxThreadsPerBlock=512, MinBlocks=1, NumStateMmaWG=2)
```

```
总寄存器 = 65536 / 512 threads = 128 regs/thread (理论上限)

分配策略:
  LdSt (WG0):  load_registers  = 24 regs  ← 搬运数据不需要很多寄存器
  MathA (WG3): aux_registers   = 104 regs ← QK^T/KK^T 计算需要中等寄存器
  Math0 (WG1): mma_registers   = 剩余均分  ← 状态 MMA 需要最多寄存器
  Math1 (WG2): mma_registers   = 同上
```

关键 API:
- `warpgroup_reg_dealloc<N>()`: 释放寄存器给其他 WG 使用（LdSt、MathA 调用）
- `warpgroup_reg_alloc<N>()`: 申请更多寄存器（Math0/1 调用）

这是 Hopper 独有的硬件特性——**Warp Group 级动态寄存器重分配**。

---

## Shared Memory 布局

```cpp
struct SharedStorage {
    TensorStorage tensors;              // Q/K/V/O/QK^T/KK^T/state 的 SMEM buffer

    QPipelineStorage  q_pipeline;       // Q 加载 pipeline 的 barrier
    KPipelineStorage  k_pipeline;       // K 加载 pipeline 的 barrier
    VPipelineStorage  v_pipeline;       // V 加载 pipeline 的 barrier
    OPipelineStorage  o_pipeline;       // O 写出 pipeline 的 barrier
    QKPipelineStorage qk_pipeline;      // QK^T pipeline 的 barrier
    KKPipelineStorage kk_pipeline;      // KK^T pipeline 的 barrier
    AlphaPipelineStorage alpha_pipeline;// α pipeline 的 barrier
    BetaPipelineStorage  beta_pipeline; // β pipeline 的 barrier

    ClusterBarrier load_warp_barrier;   // cluster 级同步
};
```

---

## 编译期 Options 的影响

前面 `.cuh` 里的 `NeedsAlpha`/`NeedsBeta` 在这里控制：

| Options 值 | 效果 |
|---|---|
| `NeedsAlpha = false` | Alpha pipeline 类型变成 `Unused`，`if constexpr` 跳过所有 alpha 加载/消费代码 |
| `NeedsBeta = false` | Beta pipeline 类型变成 `Unused`，`if constexpr` 跳过所有 beta 加载/消费代码 |

编译器彻底消除不需要的 pipeline，**不占寄存器、不占 shared memory、不生成指令**。

---

## 数据流总图

```
                    Global Memory (HBM)
                         │
         ┌───────────────┼───────────────┐
         │               │               │
    TMA Load Q/K/V   TMA Load α/β    TMA Store O
    (WG0.Warp0)      (WG0.Warp2/3)  (WG0.Warp1)
         │               │               ▲
         ▼               ▼               │
    ┌────────── Shared Memory ──────────┐
    │  Q buf  K buf  V buf  α buf β buf │
    │                O buf              │
    │        QK^T buf   KK^T buf        │
    └───────────────────────────────────┘
         │         │              ▲
         │    ┌────┘              │
         ▼    ▼                   │
    ┌─── WG3 (MathA) ───┐       │
    │ QK^T = Q · K^T     │───────┤ (via qk/kk pipeline)
    │ KK^T = K · K^T     │       │
    │ + beta 融合         │       │
    └────────────────────┘       │
                                  │
    ┌─── WG1+WG2 (Math0+Math1) ─┐
    │ 消费 QK^T, KK^T, V, α      │
    │ S = α·S + delta(K,V)       │ ← delta rule 核心递推
    │ O = Q · S                   │ ← 输出计算
    │ → 写 O 到 SMEM              │──→ O pipeline → WG0.Warp1 → GMEM
    └─────────────────────────────┘
```

---

## 核心设计总结

1. **Warp Specialized**: 4 个 WG 各司其职，数据搬运和计算完全重叠
2. **Pipeline 驱动**: 8 条 async pipeline 控制 WG 间的数据同步，零空等待
3. **寄存器重分配**: LdSt WG 释放寄存器给 Math WG，最大化 MMA 吞吐
4. **编译期裁剪**: `if constexpr` + `Unused` 类型消除不需要的 pipeline 和计算路径
5. **TMA 硬件加速**: Hopper TMA 引擎异步搬运数据，不占用 Math 单元

这个文件是 **调度层**——它决定"谁做什么"。真正的计算逻辑（`compute`、`compute_aux`、`load_qkv`、`store`）在 `CollectiveMainloop` 内部实现。
