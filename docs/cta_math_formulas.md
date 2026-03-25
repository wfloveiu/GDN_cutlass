# 单个 CTA 的完整数学公式

## 符号约定

```
一个 CTA 负责一个 (序列, head) 组合的全部 token。
序列被按 B=64 (BlkSeqKV) 切分成 N 个 chunk。

第 c 个 chunk 内的 token 索引范围: [cB, (c+1)B)
B_c = min(B, seqlen - c·B)               // 最后一个 chunk 可能不满

Q_c ∈ R^{B_c × d}                        // 第 c 个 chunk 的 query
K_c ∈ R^{B_c × d}                        // 第 c 个 chunk 的 key
V_c ∈ R^{B_c × d}                        // 第 c 个 chunk 的 value
α_c ∈ R^{B_c}                            // 第 c 个 chunk 的 forget gate (per-token)
β_c ∈ R^{B_c}                            // 第 c 个 chunk 的 update gate (per-token)

S_c ∈ R^{d × d}                          // chunk c 开始前的状态矩阵 (寄存器中)
s   = 1/√d (或用户指定)                    // 缩放因子

cumprod_α(i) = Π_{j=0}^{i} α_c[j]       // α 的前缀积
cumlog_α(i)  = Σ_{j=0}^{i} log₂(α_c[j]) // α 的对数前缀和 (实际计算方式)
                                           // cumprod_α(i) = 2^{cumlog_α(i)}

α̃[s,t] = cumprod_α(s) / cumprod_α(t)    // 从 t 到 s 的累积衰减
        = 2^{cumlog_α(s) - cumlog_α(t)}  // 实际计算方式 (数值更稳定)
```

---

## 总体公式（一个 chunk 的输出 O_c 和状态更新 S_{c+1}）

```
O_c[i] = α̃[i,0]·s · S_c · Q_c[i]^T  +  Σ_{j≤i} α̃[i,j]·s · K_c[j]^T · NewV_c[j]^T · Q_c[i]^T

S_{c+1} = cumprod_α(B_c-1) · S_c  +  Σ_{j=0}^{B_c-1} α̃[B_c-1,j] · NewV_c[j] ⊗ K_c[j]
```

其中 `NewV` 是经过 delta rule 修正的 value，通过三角求逆得到。

---

## 分步公式与代码映射

### ═══ compute_aux (WG3) ═══

#### Step A1: QK^T 矩阵乘

```
QK_raw = Q_c · K_c^T                                     ∈ R^{B_c × B_c}
```
**代码**: `gemm_zero_acc(qk_tiled_mma, Q, K, tQKrQK)` (L1180)

#### Step A2: KK^T 矩阵乘

```
KK_raw = K_c · K_c^T                                     ∈ R^{B_c × B_c}
```
**代码**: `gemm_zero_acc(kk_tiled_mma, K, K, tKKrKK)` (L1171)

#### Step A3: α 衰减融合 + scale (`qk_and_kk_epi`)

```
QK[s,t] = QK_raw[s,t] · α̃[s,t] · scale                  // 含 scale 的因果 attention 权重
KK[s,t] = KK_raw[s,t] · α̃[s,t]                           // 不含 scale
```
**代码**: `tQKrQK(i) *= alpha * scale; tKKrKK(i) *= alpha;` (L1069-1071)
其中 `alpha = exp2f(cumlog_α[s] - cumlog_α[t])`

#### Step A4: β 融合

```
KK[s,t] = KK[s,t] · β[s]                                 // β 作用在行 s 上
```
**代码**: `tKKrKK(i) *= Beta_(s)` (L1082)

#### Step A5: 因果 mask (下三角)

```
QK[s,t] = 0     if s < t                                  // 只保留因果部分
KK[s,t] = 0     if s < t
```
**代码**: `pred = s >= t; QK = pred ? QK : 0` (L1090-1093)

#### Step A6: 三角矩阵求逆 (`kk_store_and_inv`)

```
T = inv(I + strict_lower_triangular(KK))                  ∈ R^{B_c × B_c}
```

注意：`CollectiveInverse` 在求逆过程中会自动处理对角线（设为 1），所以 A5 中对角线是"garbage"无所谓。

**代码**: `collective_inverse.compute(sKK_inv)` (L1133)

#### Step A7: 后乘 β (对 T 的列)

```
T[s,t] = T[s,t] · β[t]                                   // β 融合到逆矩阵的列上
```
**代码**: `Element(float(val) * Beta(t, ...))` (L1149)

#### 产出

- `scaled_QK` → 通过 `qk_pipeline` 传给 Math0/Math1
- `T` (含 β 融合) → 通过 `kk_pipeline` 传给 Math0/Math1

---

### ═══ compute (WG1+WG2) ═══

#### Step C1: 历史输出 O₁ = S · Q^T (`TiledMmaO1`)

```
O₁ = S_c · Q_c^T                                         ∈ R^{d × B_c}
```
**代码**: `gemm_zero_acc(o1_tiled_mma, tOrKV/*=S*/, Q, tOrO)` (L869)

> 注意: 变量名 `tOrKV` 实际存的是状态 S（因为 S 的 shape 是 d×d = KV shape）

#### Step C2: O₁ 乘 α·scale (`o1_epi`)

```
O₁[d, i] = O₁[d, i] · cumprod_α(i) · scale              // 按 token i 位置乘衰减
```
**代码**: `tOrO1(i) = tOrAlphaScale_(i) * tOrO1(i)` (L816)
其中 `tOrAlphaScale` 是预计算的 `cumprod_α × scale`

#### Step C3: SK = S · K^T (`TiledMmaSK`)

```
SK = S_c · K_c^T                                          ∈ R^{d × B_c}
```
**代码**: `gemm_zero_acc(sk_tiled_mma, S, K, tSKrSK)` (L893)

#### Step C4: SK 乘 α (`sk_epi`)

```
SK[d, i] = SK[d, i] · cumprod_α(i)                       // 按 token i 位置乘衰减
```
**代码**: `tSKrSK *= cumprod_α[i]` (L733-734)

#### Step C5: ΔV = V^T - SK

```
ΔV = V_c^T - SK                                           ∈ R^{d × B_c}
```
**代码**: `tSKrV = V - Element(SK)` (L905)

> V^T 通过 `sk_load_v` 从 SMEM 加载并 S2R 转置

#### Step C6: NewV = ΔV · T^T (`TiledMmaNewV`)

```
NewV = ΔV · T^T                                           ∈ R^{d × B_c}
     = (V^T - S_c · K_c^T · diag(cumprod_α)) · T^T
```
**代码**: `gemm_zero_acc(o1_thr_mma, ΔV, T, tNewVrC)` (L915)

> T 来自 compute_aux 的 kk_pipeline

#### Step C7: 当前输出 O₂ = NewV · (scaled_QK)^T (`TiledMmaO2`)

```
O₂ = NewV · scaled_QK^T                                   ∈ R^{d × B_c}
```

第一个 chunk: `O = O₂` (从零累加)
后续 chunk: `O = O₁ + O₂` (累加到 O₁ 上)

**代码**:
- 首 block: `gemm_zero_acc(o2_tiled_mma, NewV, QK, tOrO)` (L938)
- 后续: `gemm(o2_tiled_mma, NewV, QK, tOrO)` (L940，累加到已有 O₁)

#### Step C8: 写出 O (`o_store`)

```
O_c = O₁ + O₂  → SMEM → WG0.Warp1 TMA → Global Memory
```

#### Step C9: 状态衰减

```
S_c = cumprod_α(B_c - 1) · S_c                           // 整个 block 的累积衰减
```
**代码**: `tKVrKV *= block_coeff` (L956)
其中 `block_coeff = cumprod_α[B_c - 1]`

#### Step C10: NewV 逐 token 衰减 (`kv_decay_v`)

```
NewV'[d, j] = NewV[d, j] · (cumprod_α(B_c-1) / cumprod_α(j))
            = NewV[d, j] · 2^{cumlog_α(B_c-1) - cumlog_α(j)}
```
**代码**: `coeff = exp2f(block_coeff_log - cumlog_α[tok])` (L757)

> 含义：把 NewV 的每个 token 的衰减对齐到 block 末尾

#### Step C11: 状态更新 S += NewV' · K (`TiledMmaKV`)

```
S_{c+1} = S_c · cumprod_α(B_c-1) + NewV' · K_c           ∈ R^{d × d}
         ^~~~~~~~Step C9~~~~~~~~~   ^~~~~~~Step C11~~~~~~
```
**代码**: `gemm(kv_tiled_mma, NewV', K, tKVrKV)` (L965，累加到已衰减的 S 上)

---

## 主循环结构

```
if has_initial_state:
    S₀ ← load from global memory (kv_load)
    compute_loop_body(block=0, is_first=false)      // 有初始状态，不跳过 O₁
else:
    S₀ ← 0
    compute_loop_body(block=0, is_first=true)       // 跳过 O₁ (S=0 所以 S·Q=0)

for block = 1 to N-2:
    compute_loop_body(block, is_first=false, is_final=false)

compute_loop_body(block=N-1, is_first=false, is_final=true)  // 尾部 mask

kv_store(S_N)   // 写出最终状态到 global memory
```

### is_first_block 的特殊处理

当 `is_first_block=true`（S=0 且无初始状态）:
- **跳过** O₁ (S·Q^T = 0)
- **跳过** SK (S·K^T = 0)
- ΔV = V^T (因为 SK=0)
- O = O₂ = NewV · scaled_QK^T (gemm_zero_acc，从零开始)

### is_final_block 的特殊处理

- `B = valid_seq_len < 64`: 实际有效长度可能不满一个 tile
- QK^T 和 KK^T 中 `s ≥ B` 或 `t ≥ B` 的位置置零 (L1094-1098)
- kv_decay_v 中 `tok ≥ B` 的 NewV 置零 (L759)

---

## 完整数学公式（展开形式）

将上面的分步合并，单个 chunk 的完整公式：

```
α̃[s,t] = Π_{j=t+1}^{s} α_c[j]                           // 从 t 到 s 的衰减

M = β_c · α̃ · (K_c · K_c^T)                               // α、β 融合的 KK^T
    (仅保留下三角, 对角线由求逆处理)

T = inv(I + strict_lower(M))                               // 三角求逆

ΔV = V_c^T - diag(cumprod_α) · S_c · K_c^T                // delta: 实际 V 与 S 预测的 V 之差

NewV = ΔV · T^T                                            // 修正后的 value

O_c = diag(cumprod_α · s) · S_c · Q_c^T                   // 历史项 (状态贡献)
    + NewV · (α̃ · s · tril(Q_c · K_c^T))^T                // 当前项 (chunk 内 attention)

S_{c+1} = cumprod_α(B-1) · S_c                            // 旧状态衰减
         + Σ_j α̃[B-1,j] · NewV[:,j] ⊗ K_c[j]             // 新信息写入
```

---

## 公式 ↔ MMA 映射总表

| 步骤 | 公式 | MMA 类型 | Tile Shape | 执行者 |
|------|------|----------|------------|--------|
| A1 | QK^T = Q·K^T | TiledMmaQK | (64, 64, 128) | WG3 |
| A2 | KK^T = K·K^T | TiledMmaKK | (64, 64, 128) | WG3 |
| A6 | T = inv(I+lower(KK)) | CollectiveInverse | 64×64 SMEM | WG3 |
| C1 | O₁ = S·Q^T | TiledMmaO1 | (128, 64, 128) | WG1+WG2 |
| C3 | SK = S·K^T | TiledMmaSK | (128, 64, 128) | WG1+WG2 |
| C6 | NewV = ΔV·T^T | TiledMmaNewV | (128, 64, 64) | WG1+WG2 |
| C7 | O₂ = NewV·QK^T | TiledMmaO2 | (128, 64, 64) | WG1+WG2 |
| C11 | S += NewV'·K | TiledMmaKV | (128, 128, 64) | WG1+WG2 |

---

## 为什么可以 Chunkwise 分块计算 GDN

### 问题：逐 token 递推是严格串行的

GDN 的逐 token 定义：

```
对每个 token t = 0, 1, 2, ..., L-1:
    o_t = s · S_t · q_t                         // 输出: 用当前状态查询
    S_{t+1} = α_t · S_t + newv_t ⊗ k_t          // 状态更新: 衰减旧状态 + 写入新信息
```

必须先算 S_t 才能算 S_{t+1}，**O(L) 次串行**，无法利用 GPU 并行。

### 关键推导：展开递推，分离"历史"和"chunk 内"

把一个 chunk [0, B) 内的递推逐步展开（初始状态 S₀）：

```
S_1 = α_0 · S₀ + newv_0 ⊗ k_0
S_2 = α_1 · S_1 + newv_1 ⊗ k_1
    = α_1·α_0 · S₀ + α_1·(newv_0 ⊗ k_0) + (newv_1 ⊗ k_1)
S_3 = α_2·α_1·α_0 · S₀ + α_2·α_1·(newv_0 ⊗ k_0) + α_2·(newv_1 ⊗ k_1) + (newv_2 ⊗ k_2)
...
```

归纳得到通项：

```
S_t = cumprod_α(t-1) · S₀  +  Σ_{j=0}^{t-1} α̃[t-1, j] · (newv_j ⊗ k_j)
      ^^^^^^^^^^^^^^^^         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      只依赖初始状态 S₀         只依赖 chunk 内的 token
```

**两项完全解耦**——不需要知道中间的 S_1, S_2, ...，只需要 S₀ 和 chunk 内数据。

### 输出也能拆

把 S_t 代入 o_t = s · S_t · q_t：

```
o_t = s · cumprod_α(t-1) · S₀ · q_t                          ← 历史项 O₁（代码: Step C1+C2）
    + s · Σ_{j≤t-1} α̃[t-1,j] · (k_j^T · q_t) · newv_j      ← 当前项 O₂（代码: Step C7）
```

写成矩阵形式（chunk 内所有 token 一起算）：

```
O₁ = diag(cumprod_α · s) · S₀ · Q^T                 // 一次 MMA (d×d · d×B = d×B)
O₂ = NewV · tril(α̃ · s · Q · K^T)^T                 // 两次 MMA (QK^T + NewV·QK)
O  = O₁ + O₂
```

**chunk 内 B=64 个 token 的输出通过矩阵乘法一起算出来！**

### NewV 的 chunk 内串行依赖如何消除

Delta Rule 的 newv_t = v_t - S_t · k_t，其中 S_t 在 chunk 内逐 token 变化，
看起来 newv_t 也有串行依赖。但展开后发现：

```
所有 token 的 newv 可以写成:
    ΔV    = V^T - diag(cumprod_α) · S₀ · K^T      // 只用初始状态 S₀，B 个 token 并行
    NewV  = ΔV · T^T                                 // T 一次性修正 chunk 内的连锁依赖
```

其中 T = inv(I + strict_lower(β · α̃ · K·K^T))

**T 的物理含义**：chunk 内第 j 个 token 更新状态后，会影响 j+1, j+2, ... 的 newv。
T 把这些"连锁反应"通过一次矩阵乘法一次性算出来，替代了逐 token 的串行传播。

### 为什么三角求逆是精确的（不是近似）

I + strict_lower(M) 是**单位下三角矩阵**（对角线 = 1，上三角 = 0），其逆通过 Neumann 级数：

```
(I + L)^{-1} = I - L + L² - L³ + ... + (-L)^{B-1}
```

因为 L 是严格下三角矩阵，L^B = 0（**幂零**），级数是有限项，**精确成立**，不是截断近似。
这就是 CollectiveInverse 能在 SMEM 上做精确求逆的数学保证。

### Chunk 间的衔接

```
Chunk 0: S₀ →  [并行算 B 个 token 的 O₀]  → S₁
                                                ↓ (只传 d×d 的 S₁，存在寄存器)
Chunk 1: S₁ →  [并行算 B 个 token 的 O₁]  → S₂
                                                ↓
Chunk 2: S₂ →  [并行算 B 个 token 的 O₂]  → S₃
                                                ↓
...
```

- **Chunk 内**：B=64 个 token 全部通过矩阵乘法并行计算
- **Chunk 间**：只有 d×d 的状态 S 串行传递（常驻寄存器 tKVrKV，不回写 global memory）
- **总串行步数**：从 O(L) 降到 O(L/B) = O(L/64)

### 复杂度对比

| 计算方式 | 串行步数 | 每步计算 | 适合 GPU？ |
|----------|----------|----------|-----------|
| 逐 token 递推 | O(L) | O(d²) 标量运算 | 不适合（大量串行） |
| Chunkwise (B=64) | O(L/64) | 8 次 MMA（矩阵乘） | 非常适合（MMA 高吞吐） |

### 一句话总结

> **Chunkwise 的数学本质**：通过展开递推式，证明 chunk 内所有 token 的输出和状态更新
> 只依赖 chunk 的初始状态 S₀ + chunk 内数据，可以用矩阵乘法并行计算；
> chunk 内的串行依赖（newv 的连锁反应）通过**三角矩阵精确求逆**一次性消除。
