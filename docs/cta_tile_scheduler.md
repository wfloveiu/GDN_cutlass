# CTA 划分与 TileScheduler 解析

**文件**: `include/flashinfer/flat/hopper/kernel/flat_tile_scheduler.hpp`
**角色**: 决定每个 CTA（threadblock）负责哪一段计算

---

## Grid 维度

```cpp
// GQA 模式 (num_q_heads >= num_v_heads):
grid.x = num_seqs × num_q_heads

// GVA 模式 (num_v_heads > num_q_heads):
grid.x = num_seqs × num_v_heads
```

一维 grid，`grid.y = grid.z = 1`。

**核心原则: 每个 CTA 负责一个 (序列, head) 组合的全部 token。**

---

## blockIdx.x → 任务映射

### GQA 模式 (num_q_heads >= num_v_heads)

```
blockIdx.x = seq_idx × num_q_heads + q_head_idx

seq_idx    = blockIdx.x / num_q_heads
q_head_idx = blockIdx.x % num_q_heads
v_head_idx = q_head_idx / (num_q_heads / num_v_heads)   ← 多个 q head 共享一个 kv head
k_head_idx = v_head_idx                                  ← K 和 V 的 head 相同
o_head_idx = q_head_idx                                  ← 输出按 q head 索引
```

### GVA 模式 (num_v_heads > num_q_heads)

```
blockIdx.x = seq_idx × num_v_heads + v_head_idx

seq_idx    = blockIdx.x / num_v_heads
v_head_idx = blockIdx.x % num_v_heads
q_head_idx = v_head_idx / (num_v_heads / num_q_heads)   ← 多个 v head 共享一个 q head
k_head_idx = q_head_idx                                  ← K 和 Q 的 head 相同
o_head_idx = v_head_idx                                  ← 输出按 v head 索引
```

### GroupingTag 如何选择

在 `flat_kernel_builder_delta_rule.hpp` 中：

```cpp
using GroupingTag = std::conditional_t<kIsGVA, GVATag, GQATag>;
using TileScheduler = IndividualTileScheduler<GroupingTag>;
```

由编译期 Options 中的 `kIsGVA` 决定。

---

## Head 索引关系图

### GQA: 多 Q head 共享少量 KV head

```
q_head:  0  1  2  3 │ 4  5  6  7       ← 8 个 q head
                     │
v_head:  0  0  0  0 │ 1  1  1  1       ← 2 个 v/k head
k_head:  0  0  0  0 │ 1  1  1  1
o_head:  0  1  2  3 │ 4  5  6  7       ← 按 q_head 索引

每个 CTA 对应一个 q_head，grid.x = num_seqs × 8
```

### GVA: 多 V head 共享少量 QK head

```
v_head:  0  1  2  3 │ 4  5  6  7       ← 8 个 v head
                     │
q_head:  0  0  0  0 │ 1  1  1  1       ← 2 个 q/k head
k_head:  0  0  0  0 │ 1  1  1  1
o_head:  0  1  2  3 │ 4  5  6  7       ← 按 v_head 索引

每个 CTA 对应一个 v_head，grid.x = num_seqs × 8
```

---

## 具体示例

假设 batch=2, 序列长度 [512, 256], num_q_heads=8, num_v_heads=32 (GVA 模式):

```
grid.x = 2 × 32 = 64 个 CTA

CTA  0: seq=0, v_head= 0, q_head=0, 处理 seq0 的 512 个 token (切 8 个 block)
CTA  1: seq=0, v_head= 1, q_head=0, 处理 seq0 的 512 个 token
CTA  2: seq=0, v_head= 2, q_head=0, 处理 seq0 的 512 个 token
CTA  3: seq=0, v_head= 3, q_head=0, 处理 seq0 的 512 个 token
CTA  4: seq=0, v_head= 4, q_head=1, 处理 seq0 的 512 个 token  ← q_head 换了
...
CTA 31: seq=0, v_head=31, q_head=7, 处理 seq0 的 512 个 token
CTA 32: seq=1, v_head= 0, q_head=0, 处理 seq1 的 256 个 token (切 4 个 block)
...
CTA 63: seq=1, v_head=31, q_head=7, 处理 seq1 的 256 个 token
```

---

## CTA 内部的 Block 切分

每个 CTA 拿到 `(seq_idx, q_head, v_head, tok_offset, seq_len)` 后，
按 **BlkSeqKV = 64** 将序列切成 block，**串行**处理：

```
CTA 0 负责 seq0 (长度 512):
  block 0: token [  0,  64)   ← is_first_block (初始化 or 加载 S₀)
  block 1: token [ 64, 128)
  block 2: token [128, 192)
  block 3: token [192, 256)
  block 4: token [256, 320)
  block 5: token [320, 384)
  block 6: token [384, 448)
  block 7: token [448, 512)   ← is_final_block (写出最终状态)
```

Block 间必须串行，因为状态 S 在寄存器中逐 block 递推：
```
S₀ → [block 0] → S₁ → [block 1] → S₂ → ... → S₈ → kv_store()
```

---

## IndividualTileScheduler 的"一次性"机制

```cpp
struct IndividualTileScheduler {
    bool scheduled = false;  // once flag

    WorkDesc get_next_work(...) {
        if (scheduled) {
            seq_idx = -1;     // 返回无效 → 循环退出
        } else {
            scheduled = true; // 只调度一次
        }
        return work_desc;
    }
};
```

每个 CTA 调用 `get_next_work()` 只会得到**一个任务**，做完就退出。
这意味着：
- 第一次调用：返回有效的 `(seq_idx, head_idx, ...)`
- 第二次调用：返回 `seq_idx = -1`，`is_valid()` 为 false，循环结束

**对比（未启用）**: 代码中注释掉了 `PersistentTileScheduler`：
```cpp
// using TileScheduler = std::conditional_t<kIsPersistent,
//     PersistentTileScheduler, IndividualTileScheduler>;
```
Persistent 模式下 CTA 会持久驻留，动态抢多个任务，当前没有启用。

---

## WorkDesc：CTA 的"工作描述符"

```cpp
struct WorkDesc {
    int32_t seq_idx;            // 哪个序列
    int32_t private_q_head_idx; // Q head 索引
    int32_t private_v_head_idx; // V head 索引
    int64_t tok_offset;         // cu_seqlens[seq_idx]，packed 序列中的偏移
    int64_t seq_len;            // 序列长度

    // 派生索引 (GQA vs GVA 不同)
    q_head_idx()  → private_q_head_idx
    k_head_idx()  → GQA: v_head_idx, GVA: q_head_idx
    v_head_idx()  → private_v_head_idx
    o_head_idx()  → GQA: q_head_idx, GVA: v_head_idx
};
```

`tok_offset` 配合 `cu_seqlens` 实现 variable-length packed 序列的寻址：
```
cu_seqlens = [0, 512, 768]

seq 0: tok_offset=0,   seq_len=512
seq 1: tok_offset=512, seq_len=256
```

---

## 并行度分析

```
GPU 并行度 = num_seqs × max(num_q_heads, num_v_heads) 个 CTA

并行维度:
  ├─ 跨序列并行: 不同序列完全独立
  └─ 跨 head 并行: 同一序列的不同 head 完全独立

串行维度:
  └─ 序列内的 token: 因为状态递推 S_{t+1} = f(S_t)，必须串行
```

这意味着：
- **长序列**: 单个 CTA 工作量大（串行处理更多 block），但不影响其他 CTA
- **大 batch + 多 head**: GPU 利用率高（更多独立 CTA 并行）
- **小 batch + 少 head**: GPU 利用率低（CTA 数不足以填满所有 SM）

### 与 FlashAttention 的区别

| | FlashAttention | Delta Rule Prefill |
|---|---|---|
| CTA 粒度 | (seq, head, **q_tile**) | (seq, head) |
| 序列内并行 | 是（Q 的不同 tile 可并行） | 否（状态递推必须串行） |
| 需要 reduce | 是（合并不同 KV tile 的 softmax） | 否 |
| Grid 大小 | num_seqs × num_heads × **num_q_tiles** | num_seqs × num_heads |

Delta Rule 的 grid 更小，但每个 CTA 做的工作更多。
