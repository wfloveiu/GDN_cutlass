# prefill_kernel_delta_rule_sm90.cuh 解析

**文件位置**: `include/flashinfer/flat/prefill/prefill_kernel_delta_rule_sm90.cuh`
**角色**: dispatch 之后的下一跳 —— 根据编译期选项组装 CUTLASS kernel 并启动

---

## 函数签名

```cpp
template <bool IsGVA, bool NeedsBeta, bool NeedsAlpha, bool InitStateFromInput,
          typename ArchTag, typename TO, typename TQKV, typename TState>
void launch_delta_rule_prefill_kernel_gbai(
    cudaStream_t stream, TO* output, TState* output_state,
    TQKV const* q, TQKV const* k, TQKV const* v,
    TState const* input_state, float const* alpha, float const* beta,
    int64_t const* cu_seqlens, uint8_t* workspace_buffer,
    int32_t num_seqs, int32_t num_q/k/v/o_heads, int32_t head_size,
    int64_t total_seqlen, float scale, int32_t sm_count);
```

前 4 个 bool 全部是**编译期模板参数**——上游 16 路 if-else dispatch 的产物。

---

## 三个阶段

### 阶段 1：编译期类型组装 (L49-84)

#### 1a. Options 链——把 bool 变成类型系统里的"配置"

```
DefaultOptions{}
  → +kIsDeltaRule = true          (固定: 这是 delta rule, 不是普通 attention)
  → +kIsGVA = IsGVA               (GVA 模式 vs GQA 模式)
  → +kNeedsBeta = NeedsBeta       (是否有 update gate β)
  → +kNeedsAlpha = NeedsAlpha     (是否有 forget gate α)
  → +kInitStateFromInput = InitStateFromInput  (是否有初始状态 S₀)
= Options 类型
```

这些 Options 会传入 `FlatBuilderDeltaRule`，在其内部决定：
- mainloop 是否加载 alpha/beta
- epilogue 是否写出/读入 state
- MMA pipeline 是否包含 gate 融合计算

#### 1b. Operation 类型组装

```cpp
TileShape = Shape<_64, _64, _128>        // M=64, N=64, K=128 的 tile
Scheduler = KernelTmaWarpSpecializedCooperative  // Hopper 4-WG 协作调度

Operation = Universal<
    FlatBuilderDeltaRule<
        T,              // 数据类型 (cutlass::half_t / bfloat16_t)
        float,          // 累加类型
        float,          // 状态类型
        TileShape,
        LayoutQ/K/V/O,  // tuple<int64_t, _1, int32_t> = (tok_stride, 1, head_stride)
        Scheduler,
        Options         // ← 5 个编译期选项在这里生效
    >::Kernel           // Builder 产出的具体 kernel 类型
>
```

关键理解：
- `FlatBuilderDeltaRule` 是一个 **kernel builder**，它读取 Options，选择合适的 mainloop/epilogue 组件，拼出一个完整的 Kernel 类型
- `Universal<Kernel>` 是 CUTLASS 的 device-level 包装，提供标准三步接口

#### 1c. Layout 语义

```cpp
LayoutQ = tuple<int64_t, _1, int32_t>
//              ^tok_stride ^head_stride
//                     ^head_dim 内部连续 (编译期常量 1)
```

对应 tensor shape `[total_seq_len, num_heads, head_size]`:
- `tok_stride = num_heads * head_size`（跳一个 token）
- `_1{}`（head_dim 内部连续，编译器可优化为连续内存访问）
- `head_stride = head_size`（跳一个 head）

---

### 阶段 2：运行时参数填充 (L89-127)

```cpp
Arguments {
    .problem_size = {
        cu_seqlens, total_seqlen, num_seqs,   // "要算多少序列、多长"
        num_q/k/v/o/sab_heads, head_size       // "head 配置"
    },
    .mainloop = {
        ptr_Q/K/V/O + stride,                  // "数据在哪、怎么跳"
        ptr_output_state, ptr_input_state,     // "状态在哪"
        scale,                                  // "缩放因子 1/√d"
        alpha_ptr + alpha_stride,              // "forget gate α"
        beta_ptr  + beta_stride                // "update gate β"
    },
    .hw_info = { sm_count }                    // "GPU 有多少 SM"
}
```

`num_sab_heads = max(num_q_heads, num_v_heads)` —— alpha/beta 和 output_state 的 head 维度统一取最大值。

---

### 阶段 3：CUTLASS 标准三步曲 (L129-143)

```cpp
op.can_implement(arguments);    // ① CPU: 检查参数合法性 (tile 对齐、head_size 支持等)
op.initialize(arguments, workspace_buffer, stream);  // ② GPU: 写 TMA 描述符到 workspace
op.run(stream);                 // ③ GPU: 启动主 kernel
```

| 步骤 | 执行位置 | 作用 |
|------|----------|------|
| `can_implement` | CPU | 参数校验，不合法直接报错 |
| `initialize` | GPU (小 kernel) | 往 workspace_buffer 写 TMA tensormap 描述符 |
| `run` | GPU (主 kernel) | 启动 Warp Specialized Delta Rule kernel |

`initialize` 写入的 TMA 描述符就是 `workspace_size = sm_count * 128` 字节的用途。

---

## 核心设计思想

**编译期 Options 驱动 kernel 组装**：

```
4 个 bool 模板参数
    ↓
Options 链 (Tag → true_type / false_type)
    ↓
FlatBuilderDeltaRule 读取 Options
    ↓ 选择不同的 mainloop (是否加载 alpha/beta)
    ↓ 选择不同的 epilogue (是否读写 state)
    ↓ 选择不同的 MMA 路径 (是否融合 gate 计算)
    ↓
产出一个专用的 Kernel 类型
    ↓
Universal<Kernel> 包装
    ↓
can_implement → initialize → run
```

每个 bool 组合产出一个**精简的专用 kernel**——不需要的功能在编译期被完全消除，零运行时开销。

---

## 下游文件指引

| 想了解... | 看哪个文件 |
|----------|-----------|
| `FlatBuilderDeltaRule` 如何根据 Options 拼 kernel | `flat_kernel_builder_delta_rule.hpp` |
| Options / Tag 的定义 | `flashinfer/flat/common.hpp` |
| GPU kernel 实际计算逻辑 (4-WG 协作) | `flat_fwd_kernel_*.cuh` |
| `Universal` device 包装 | `flashinfer/flat/hopper/device/device_universal.hpp` |
