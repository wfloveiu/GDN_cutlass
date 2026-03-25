# gdn_prefill.py 核心代码解析：`_get_module().gdn_prefill(...)` 调用链

## 1. 聚焦代码 (L120-132)

```python
_get_module().gdn_prefill(
    output,          # [total_seq_len, num_o_heads, head_size], 输出 tensor
    output_state,    # [num_seqs, num_sab_heads, head_size, head_size], 输出状态(fp32)
    q,               # [total_seq_len, num_q_heads, head_size], 查询
    k,               # [total_seq_len, num_k_heads, head_size], 键
    v,               # [total_seq_len, num_v_heads, head_size], 值
    cu_seqlens.to(torch.int64),  # [num_seqs + 1], 累积序列长度
    initial_state,   # Optional: 初始 KV 状态
    g,               # Optional: forget gate (alpha), float32
    beta,            # Optional: update gate, float32
    scale if scale is not None else 0.0,  # 缩放因子，0.0 表示自动计算 1/sqrt(d)
    workspace_buffer,  # TMA Store 用的工作区 buffer
)
```

这一行代码看似简单，实际上串联了 **Python → JIT 编译 → TVM-FFI → C++ → CUDA Kernel** 整条链路。下面逐层拆解。

---

## 2. `_get_module()` 做了什么？

### 2.1 定义 (gdn_prefill.py L41-44)

```python
@functools.cache
def _get_module():
    """Build and load the GDN prefill kernel module."""
    return build_and_load_module()
```

`@functools.cache` 保证 **全进程只执行一次**。首次调用触发 JIT 编译，后续调用直接返回已加载的模块对象。

### 2.2 `build_and_load_module()` 内部流程 (build.py L293-321)

```
build_and_load_module()
  ├─ Step 1: _generate_kernel_instances(gen_dir)
  │     → Jinja2 渲染 32 个 .cu 文件
  │       (2 dtypes × 16 bool 组合: is_gva, needs_beta, needs_alpha, init_state)
  │     → 复制 gdn_prefill_launcher.cu, prefill_kernel_delta_rule_sm90.cu
  │     → 总共 34 个源文件
  │
  ├─ Step 2: _generate_ninja(name, sources, build_dir, ...)
  │     → 生成 build.ninja 文件
  │     → 编译规则: nvcc -gencode=arch=compute_90a,code=sm_90a ...
  │
  ├─ Step 3: _run_ninja(build_dir, ninja_path)
  │     → 调用 ninja 并行编译 34 个 .cu → .cuda.o → 链接成 .so
  │     → 输出: .cache/build/gdn_prefill_sm90_standalone.so
  │
  └─ Step 4: tvm_ffi.load_module(so_path)
        → 加载 .so 动态库
        → 返回一个 module 对象，其中注册了 C++ 导出的函数
```

### 2.3 返回值是什么？

`tvm_ffi.load_module()` 返回一个 **TVM Module 对象**。它的行为类似一个命名空间/字典——可以通过 **属性访问** 调用 .so 中注册的 C++ 函数。

---

## 3. `.gdn_prefill(...)` 如何映射到 C++？

### 3.1 TVM-FFI 导出机制

在 `csrc/gdn_prefill_launcher.cu` 最后一行：

```cpp
TVM_FFI_DLL_EXPORT_TYPED_FUNC(gdn_prefill, gdn_prefill);
//                             ^~~~~~~名称   ^~~~~~~C++函数
```

这个宏将 C++ 函数 `flashinfer::gdn_prefill` 注册到 .so 的符号表中，名字为 `"gdn_prefill"`。

当 Python 侧调用 `module.gdn_prefill(...)` 时，TVM-FFI 框架：
1. 查找 .so 中名为 `"gdn_prefill"` 的注册函数
2. 自动将 PyTorch Tensor 转换为 `TensorView`（通过 DLPack 零拷贝协议）
3. 将 Python `None` 转换为 `Optional<TensorView>` 的空值
4. 将 Python `float` 转换为 C++ `double`
5. 调用 C++ 函数

### 3.2 Python 参数 → C++ 参数映射

```
Python 侧                          C++ 侧 (gdn_prefill_launcher.cu L70-73)
─────────────────────────────────  ─────────────────────────────────────────
output         (torch.Tensor)   →  TensorView output
output_state   (torch.Tensor)   →  TensorView output_state
q              (torch.Tensor)   →  TensorView q
k              (torch.Tensor)   →  TensorView k
v              (torch.Tensor)   →  TensorView v
cu_seqlens     (torch.Tensor)   →  TensorView cu_seqlens
initial_state  (None or Tensor) →  Optional<TensorView> input_state
g              (None or Tensor) →  Optional<TensorView> alpha      ← 注意命名！
beta           (None or Tensor) →  Optional<TensorView> beta
scale          (float or 0.0)   →  double scale
workspace_buffer (torch.Tensor) →  TensorView workspace_buffer
```

> **注意命名差异**：Python 侧的 `g`（forget gate）在 C++ 侧叫 `alpha`。这是因为 Gated Delta Rule 的原始论文中用 α 表示遗忘门。

### 3.3 TensorView 是零拷贝的

`TensorView` 底层使用 DLPack 协议，它只包装了指向 GPU 显存的指针、shape、stride 等元信息，**不会拷贝数据**。PyTorch Tensor 和 TVM TensorView 共享同一块 GPU 内存。

---

## 4. C++ 函数 `gdn_prefill()` 内部做了什么？

```
gdn_prefill()  (gdn_prefill_launcher.cu L70-173)
  │
  ├─ (1) 提取 shape 信息
  │     num_seqs, packed_seq, head_size, num_q/k/v_heads
  │
  ├─ (2) 校验 head 配置 (GQA vs GVA)
  │     GQA: num_q_heads >= num_v_heads, q_heads = ratio * v_heads
  │     GVA: num_v_heads >  num_q_heads, v_heads = ratio * q_heads
  │
  ├─ (3) 校验所有 tensor 的 dtype、shape、contiguous、CUDA device
  │     - output/q/k/v: float16 或 bfloat16
  │     - output_state: float32
  │     - alpha/beta: float32
  │     - cu_seqlens: int64
  │     - workspace_buffer: uint8
  │
  ├─ (4) 处理 Optional 参数
  │     alpha(g), beta, initial_state → nullptr 如果 None
  │
  ├─ (5) scale == 0.0 时自动计算为 1/sqrt(head_size)
  │
  ├─ (6) 获取 sm_count 和 CUDA stream
  │
  └─ (7) 调用 gdn_prefill_launcher() 进入 kernel 层
```

---

## 5. 从 `gdn_prefill_launcher` 到 GPU Kernel

```
gdn_prefill_launcher()  (gdn_prefill_launcher.cu L36-68)
  │
  ├─ DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(dtype, DType, ...)
  │     → 根据 dtype 编译期分发: half 或 nv_bfloat16
  │
  └─ flat::launch_delta_rule_prefill_kernel<Sm90, DType, DType, float>(...)
       │  (prefill_kernel_delta_rule_sm90.cu L30-91)
       │
       ├─ 根据 4 个运行时 bool 做 16 路分发:
       │     is_gva, needs_beta, needs_alpha, init_state
       │
       └─ launch_delta_rule_prefill_kernel_gbai<true/false, ...>()
            │  (prefill_kernel_delta_rule_sm90.cuh L34-147)
            │
            ├─ 构造编译期 Options (Tag::kIsDeltaRule, kIsGVA, kNeedsBeta, ...)
            ├─ 用 CUTLASS 风格组装 Operation 类型
            ├─ 填充 Arguments (problem_size, mainloop params, hw_info)
            ├─ op.can_implement(arguments)  → 检查参数合法性
            ├─ op.initialize(arguments, workspace_buffer, stream)
            └─ op.run(stream)  → 启动 GPU Kernel
```

---

## 6. 关键设计点总结

### 6.1 两级缓存策略

| 层级 | 缓存机制 | 作用 |
|------|----------|------|
| Python 层 | `@functools.cache` on `_get_module()` | 进程内只编译+加载一次 |
| 文件系统层 | `.cache/build/*.so` + ninja 增量构建 | 跨运行复用编译产物 |

### 6.2 workspace_buffer 的用途

```python
workspace_size = _get_sm_count(q.device) * 128  # 每个 SM 128 字节
```

这块 buffer 用于 Hopper TMA (Tensor Memory Accelerator) Store 操作。TMA 需要每个 SM 一个 128 字节的 tensormap 描述符来描述输出 tensor 的内存布局，kernel 在 `initialize` 阶段写入这些描述符。


### 6.4 可选参数的处理模式

Python 的 `None` 通过 TVM-FFI 自动映射为 C++ 的 `Optional<TensorView>`：
- C++ 用 `.has_value()` 检查是否提供
- 未提供时设为 `nullptr`，kernel 内部据此选择不同的计算路径
- 这 3 个 Optional（alpha, beta, initial_state）对应编译期的 3 个 bool 模板参数（needs_alpha, needs_beta, init_state），通过运行时检查后分发到对应的预编译 kernel 实例

### 6.5 完整数据流一览

```
Python (PyTorch Tensor, GPU memory)
   │
   │  TVM-FFI: DLPack 零拷贝
   ▼
C++ gdn_prefill (TensorView, 指向同一块 GPU memory)
   │
   │  提取 raw pointer
   ▼
C++ gdn_prefill_launcher (void*, 裸指针)
   │
   │  dtype dispatch → static_cast
   ▼
C++ launch_delta_rule_prefill_kernel<Sm90, half/bf16, half/bf16, float>
   │
   │  bool dispatch (16 路)
   ▼
C++ launch_delta_rule_prefill_kernel_gbai<is_gva, needs_beta, needs_alpha, init_state>
   │
   │  CUTLASS Operation: can_implement → initialize → run
   ▼
GPU Kernel: FlatKernelTmaWarpSpecializedDeltaRule::operator()
   │
   ├─ WG0 (LdSt):  TMA 加载 Q/K/V/alpha/beta，TMA 存储 O
   ├─ WG1 (Math0): State MMA (delta rule 状态递推)
   ├─ WG2 (Math1): State MMA (delta rule 状态递推)
   └─ WG3 (MathA): 辅助 MMA (QK^T, KK^T 计算 + beta 融合)
```
