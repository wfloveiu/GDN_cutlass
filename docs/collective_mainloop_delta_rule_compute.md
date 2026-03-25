# CollectiveMainloop compute() 与 compute_aux() 详解

**文件**: `include/flashinfer/flat/hopper/collective/flat_collective_tma_warpspecialized_delta_rule.hpp`
**角色**: Delta Rule 的核心数学计算——状态递推 + 输出生成

---

## 背景：Gated Delta Rule 数学公式

对序列中的每个 chunk（tile），Gated Delta Rule 做以下计算：

```
给定: Q, K, V, α (forget gate), β (update gate), S (状态矩阵 d×d)

对每个 chunk [t₀, t₁):
  1. NewV = (V^T - S·K^T) · T^T       // 修正的 value（chunkwise delta）
       其中 T = inv(I + strict_lower(β·α·K·K^T))  // 三角求逆
  2. O = Q·S·(α·scale) + (α·scale·Q·K^T)·NewV  // 输出 = 历史项 + 当前项
  3. S ← α_block · S + NewV · K        // 状态更新
```

这三步分别对应 `compute()` 中的不同 MMA 操作。

---

## 两个函数的分工

```
compute()      — WG1 + WG2 (Math0 + Math1) 执行
                 负责: O 计算 + S 更新 + SK/NewV 中间结果
                 消费: Q, K, V, α, QK^T, KK^T_inv

compute_aux()  — WG3 (MathA) 执行
                 负责: QK^T 和 KK^T 计算 + 因果 mask + α/β 融合 + 三角求逆
                 消费: Q, K, α, β
                 生产: scaled QK^T → qk_pipeline, inv(KK^T) → kk_pipeline
```

---

## compute_aux() 详解 (WG3: 辅助计算)

### 每个 block 的循环体 `compute_aux_loop_body`:

```
Step 1: KK^T = K · K^T                    [WGMMA]
Step 2: QK^T = Q · K^T                    [WGMMA]
         ↓ 等待两个 MMA 完成
Step 3: qk_and_kk_epi() — 后处理融合:
         ├─ α 缩放:  QK^T[s,t] *= exp2(cumlog_α[s] - cumlog_α[t]) * scale
         │           KK^T[s,t] *= exp2(cumlog_α[s] - cumlog_α[t])
         ├─ β 融合:  KK^T[s,t] *= β[s]
         ├─ 因果 mask: s < t → 置零 (保留下三角)
         └─ 尾部 mask: s >= B 或 t >= B → 置零
Step 4: kk_store_and_inv() — KK^T 三角求逆:
         ├─ 写 KK^T 到 SMEM
         ├─ CollectiveInverse 在 SMEM 上原地求逆
         │   T = inv(I + strict_lower(KK^T))
         ├─ (如果 NeedsBeta) 读回 T, 乘 β[t], 写回 SMEM
         └─ 通过 kk_pipeline 发给 Math0/Math1
Step 5: qk_store() — 写 scaled QK^T 到 SMEM
         └─ 通过 qk_pipeline 发给 Math0/Math1
```

### α 的预处理 (AlphaProcessor)

α 在加载阶段（WG0.Warp3）就被预处理为 3 个值：
```
cumsum_log[i] = Σ_{j≤i} log₂(α[j])        // 对数累积和（warp-level prefix sum）
cumprod[i]    = exp2(cumsum_log[i])         // = Π_{j≤i} α[j]
cumprod_s[i]  = cumprod[i] * scale          // 预乘 scale
```

这样在 `qk_and_kk_epi()` 中只需做一次 `exp2(差值)` 就能得到任意 [s,t] 位置的衰减系数：
```
α衰减[s,t] = Π_{j=t+1}^{s} α[j] = exp2(cumlog[s] - cumlog[t])
```

---

## compute() 详解 (WG1+WG2: 主计算)

### 6 种 MMA 操作

| 变量名 | 操作 | TileShape | 含义 |
|--------|------|-----------|------|
| `TiledMmaO1` | S · Q (实际 KV · Q) | (D_v, D_q, D_k) = (128, 64, 128) | 历史项: O₁ = S · Q^T |
| `TiledMmaO2` | NewV · QK^T | (D_v, Q_blk, K_blk) = (128, 64, 64) | 当前项: O₂ = NewV · (scaled QK^T)^T |
| `TiledMmaSK` | S · K^T | (D_v, K_blk, D_k) = (128, 64, 128) | 状态投影: SK = S · K^T |
| `TiledMmaNewV` | (V^T - SK) · T^T | (D_v, K_blk, K_blk) = (128, 64, 64) | 修正 value |
| `TiledMmaKV` | NewV · K | (D_v, D_k, K_blk) = (128, 128, 64) | 状态更新: S += NewV · K |
| (QK, KK 在 compute_aux) | | | |

### 每个 block 的循环体 `compute_loop_body`:

```
输入: S (寄存器中的 d×d 状态矩阵 tKVrKV)

━━━ Step 1: 历史输出 O₁ = S · Q^T ━━━

  等待 Q 到达 SMEM (q_pipeline)
  等待 α 到达 SMEM (alpha_pipeline)

  [如果不是第一个 block]:
    tOrO = S × Q^T                         [TiledMmaO1, WGMMA]
    tOrO *= cumprod(α) * scale             (o1_epi: 按 token 位置乘衰减系数)

━━━ Step 2: SK = S · K^T ━━━

  等待 K 到达 SMEM (k_pipeline)

  [如果不是第一个 block]:
    tSKrSK = S × K^T                       [TiledMmaSK, WGMMA]

━━━ Step 3: 修正 V → NewV ━━━

  等待 V 到达 SMEM (v_pipeline)
  tSKrV = V^T (从 SMEM 加载到寄存器, S2R 转置)

  [如果不是第一个 block]:
    tSKrSK *= cumprod(α)                   (sk_epi: α 缩放)
    tSKrV = V^T - S·K^T                   (V^T - SK 逐元素减)

  等待 T^T 到达 SMEM (kk_pipeline, 来自 compute_aux 的三角逆矩阵)
  tNewVrC = (V^T - SK) × T^T               [TiledMmaNewV, WGMMA]
  释放 V, KK pipeline

━━━ Step 4: 当前输出 O₂ = QK^T · NewV ━━━

  等待 scaled QK^T 到达 SMEM (qk_pipeline, 来自 compute_aux)

  [第一个 block]:
    tOrO = NewV^T × (scaled QK^T)          [TiledMmaO2, WGMMA, 从零开始]
  [其他 block]:
    tOrO += NewV^T × (scaled QK^T)         [TiledMmaO2, WGMMA, 累加到 O₁ 上]

  释放 QK pipeline
  写 O 到 SMEM → O pipeline → WG0.Warp1 TMA 写出

━━━ Step 5: 状态更新 S ← α·S + NewV·K ━━━

  block_coeff = cumprod(α)[末位]           (整个 block 的累积衰减)
  S *= block_coeff                          (历史状态衰减)
  NewV 逐 token 施加衰减                    (kv_decay_v: 按 token 位置除以 α 前缀积)

  S += NewV × K                             [TiledMmaKV, WGMMA]

  释放 K, α pipeline
```

### 主循环结构

```cpp
// Block 0: 特殊处理
if (!kInitStateFromInput)
    clear(S); compute_loop_body(0, is_first=true,  is_final=true/false)
else
    kv_load(S); compute_loop_body(0, is_first=false, is_final=true/false)

// Block 1 ~ N-2: 常规
for (blk = 1; blk < num_blocks-1; ++blk)
    compute_loop_body(blk, is_first=false, is_final=false)

// Block N-1: 尾部（需要 mask 超出序列长度的部分）
compute_loop_body(num_blocks-1, is_first=false, is_final=true)

// 写出最终状态
kv_store()
```

`is_first_block` 和 `is_final_block` 都是 **编译期 bool**（`cute::true_type/false_type`），通过 `if constexpr` 消除不需要的分支。

---

## WG1 与 WG2 的协作机制

两个 Math WG 共享同一个状态矩阵 `tKVrKV`，通过 `OrderedMathBarriers` 保序：

```
math_barriers.ordered_or_wait(warpgroup_idx)  // 等轮到自己
warpgroup_arrive()
gemm(...)                                       // WGMMA 发射
warpgroup_commit_batch()
math_barriers.notify_next_blocked(warpgroup_idx)  // 通知下一个 WG
warpgroup_wait<0>()                             // 等 MMA 完成
```

这确保 WG1 和 WG2 **交替串行执行每个 MMA**——虽然是两个 WG，但对状态的读写严格有序。两个 WG 的意义在于可以利用 Hopper 的 **寄存器重分配** 获得更多寄存器（每个 WG 的 MMA 都操作各自持有的状态分片）。

---

## 数据流总图

```
                         WG3 (MathA: compute_aux)
                    ┌────────────────────────────────┐
  Q (SMEM) ────────>│  QK^T = Q · K^T                │
  K (SMEM) ────────>│  KK^T = K · K^T                │
  α (SMEM) ────────>│  × α衰减 + 因果mask            │
  β (SMEM) ────────>│  × β融合                       │
                    │  T = inv(I + lower(KK^T))      │
                    └──────┬──────────────┬──────────┘
                           │              │
                    qk_pipeline      kk_pipeline
                           │              │
                           ▼              ▼
              WG1+WG2 (Math0+Math1: compute)
  ┌────────────────────────────────────────────────────────┐
  │  S (寄存器, d×d)                                        │
  │                                                        │
  │  O₁ = S · Q^T × (α·scale)          ← 历史项            │ ← Q (SMEM)
  │  SK = S · K^T × α                                      │ ← K (SMEM)
  │  ΔV = V^T - SK                                         │ ← V (SMEM)
  │  NewV = ΔV · T^T                                       │ ← T (kk_pipeline)
  │  O₂ = NewV · (scaled QK^T)^T       ← 当前项            │ ← QK^T (qk_pipeline)
  │  O = O₁ + O₂                       → o_pipeline        │
  │                                                        │
  │  S ← α_block · S + NewV' · K       ← 状态更新          │ ← K (SMEM)
  └────────────────────────────────────────────────────────┘
              │                                    │
        o_pipeline                          kv_store()
              ↓                                    ↓
     WG0.Warp1: TMA Store O             Global Memory: output_state
```

---

## 关键设计总结

1. **chunkwise 分块**: 序列被切成 BlkSeqKV=64 的 chunk，每个 chunk 内做精确的 delta rule 递推
2. **三角求逆**: `CollectiveInverse` 在 SMEM 上原地计算 `inv(I + strict_lower(β·α·KK^T))`，这是 delta rule 的核心创新——通过 Woodbury 变换把递推转化为可并行的矩阵运算
3. **α 预处理为 log-cumsum**: 避免在每个 MMA 后做逐元素乘法，改为在加载阶段一次性计算 log 前缀和，使用时只需一次 `exp2(差值)`
4. **状态在寄存器中**: `tKVrKV` (d×d 的 S 矩阵) 始终驻留在寄存器中，跨 block 保持——这是 delta rule prefill 的灵魂，避免反复读写 global memory
5. **Pipeline 协作**: compute_aux 提前算好 QK^T 和 T，通过 pipeline 传给 compute，实现**辅助计算和主计算的重叠**
