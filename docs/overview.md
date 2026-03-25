文件层次

```
你已读完 ✅                          接下来 ⬇️
─────────────────────────────────────────────────────────

gdn_prefill.py          ✅  Python API 层
build.py                ✅  JIT 编译系统
gdn_prefill_launcher.cu ✅  TVM-FFI 入口 + dtype dispatch
prefill_kernel_delta_rule_sm90.cu ✅  4-bool dispatch

                         ↓↓↓ 从这里开始 ↓↓↓

① include/.../prefill_kernel_delta_rule_sm90.cuh    ← kernel 组装层
   "dispatch 之后到底 launch 了什么？"
   - launch_delta_rule_prefill_kernel_gbai() 的实现
   - 如何用 CUTLASS 风格组装 Operation 类型
   - Arguments 构造、can_implement、initialize、run

② include/.../prefill_kernel.hpp                    ← 接口声明
   - launch 函数的声明
   - 各种 kernel 的统一入口

③ csrc/gdn_prefill_sm90_kernel_inst.jinja           ← Jinja2 模板
   "32 个 .cu 文件长什么样？"
   - 模板如何生成 explicit instantiation
   - 理解 build.py 中 VARIANTS 循环对应什么

④ include/.../flat_fwd_kernel_*.cuh                 ← GPU Kernel 核心
   "GPU 上到底在算什么？"
   - Warp Specialized 架构 (LdSt / Math0 / Math1 / MathA)
   - TMA 加载 Q/K/V
   - Delta Rule 状态递推: S_{t+1} = α·S_t + β·(k⊗v)
   - MMA 计算 QK^T, output = Q·S

⑤ bench.py + test 文件                              ← 验证层
   "怎么跑起来、怎么验证正确性？"
```