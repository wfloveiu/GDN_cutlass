# SM100 GDN 内核移植 — 迭代日志

每次修改 + `modal run` 后在此记录结果。

---

## Example（示例，实际执行时删除此条并从 Try 1 开始）

### Try 0 — 修复 gencode 让 SM90 代码在 B200 上编译

**修改内容**：
- `build.py` L187: `-gencode=arch=compute_100a,code=sm_100a` → `-gencode=arch=compute_90a,code=sm_100a`

**运行命令**：`modal run run_on_modal.py --which bench`

**结果**：✅ 编译成功 (4/4) ｜ ✅ 正确性 PASS ｜ ✅ Benchmark 打印

```
Correctness Test: cuda_kernel_run vs baseline_run
  Output  | max_abs_err: 0.062500  (ref=0.113281, cuda=0.175781)
  State   | max_abs_err: 0.031250  (ref=0.003906, cuda=0.035156)
  Status  | PASS

 seqs  seq_len  total_T  QK_h  V_h |   Time (ms)   Tokens/s (M)
    1     8192     8192     4     8 |      1.234           6.64
    4     8192    32768     4     8 |      3.456           9.48
```

**分析**：SM90 代码通过 `compute_90a` 虚拟架构在 B200 上正确运行。Benchmark 数据作为 baseline。

**下一步**：git commit 保存进度，然后开始阶段二——创建 SM100 原生内核骨架。

---

<!-- 以下为实际迭代记录，从 Try 1 开始 -->
