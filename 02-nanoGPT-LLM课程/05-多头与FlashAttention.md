# 多头注意力与 Flash Attention

> 🤖 **从算法到 Infra 读透 GPT** 系列 · 第 5 / 10 篇 · 预计阅读 12 分钟
>
> 第 4 篇讲的是"单头"注意力。实际 GPT 用**多头**——把注意力分成多个并行的小注意力。这一篇讲多头的张量操作（很多人卡在 `view/transpose`），以及 nanoGPT 用的 **Flash Attention** 这个关键工程优化。这是"算法 + Infra"结合最典型的一篇。

**🧭 系列导航**：[← 上一篇：自注意力](04-自注意力.md) · [📚 目录](README.md) · 下一篇：[Block 归一化·残差·MLP →](06-Block归一化残差MLP.md)

---

## 📖 本篇目录

- [5.1 为什么要多头](#5-1)
- [5.2 多头的张量操作（关键！）](#5-2)
- [5.3 Flash Attention：关键 infra 优化](#5-3)
- [5.4 nanoGPT 怎么用 Flash Attention](#5-4)
- [小结](#summary)

---

<a id="5-1"></a>
## 5.1 为什么要多头

单头注意力只有"一种"关注模式。但一个 token 可能需要同时关注多种关系：

- 语法上的主谓关系
- 指代关系（"它"指"猫"）
- 局部相邻关系

**多头注意力（Multi-Head Attention）** 的思路：把 `C` 维拆成 `H` 个"头"，**每个头在自己的
低维子空间里独立做一遍 [第 4 篇](04-自注意力.md) 的注意力**，各自学不同的关注模式，最后拼起来。

nanoGPT 默认 `n_head=12`，`n_embd=768`，所以每个头维度：

```
dₖ = C / H = 768 / 12 = 64
```

<a id="5-2"></a>
## 5.2 多头的张量操作（关键！）

很多人读 attention 代码卡在这几行 `view/transpose`。我们逐行拆形状。

```python
B, T, C = x.size()       # 比如 (12, 1024, 768)

q, k, v = self.c_attn(x).split(self.n_embd, dim=2)   # 各 (B, T, C)

# 把 C 拆成 (n_head, head_size)，再把 head 维提到前面
k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
```

形状变换的意图：

```
(B, T, C)
   │  view: 把 C=768 拆成 (nh=12, hs=64)
   ▼
(B, T, nh, hs)
   │  transpose(1,2): 交换 T 和 nh
   ▼
(B, nh, T, hs)   ← 现在 (B, nh) 当作"批"维，每个头是独立的 (T, hs) 注意力问题
```

> 🔑 **关键直觉**：变成 `(B, nh, T, hs)` 后，前两维 `(B, nh)` 都当成 batch，
> PyTorch 会**对每个 (batch, head) 并行地**做 [第 4 篇](04-自注意力.md) 那套 `(T, hs)` 注意力。
> 12 个头一次算完，不用写循环。

算完注意力后再拼回来：

```python
y = y.transpose(1, 2).contiguous().view(B, T, C)   # (B,nh,T,hs) → (B,T,nh,hs) → (B,T,C)
y = self.resid_dropout(self.c_proj(y))             # 输出投影 c_proj: C → C
```

- `transpose(1,2)` 把头维换回去，`view(B,T,C)` 把 12 个头的 64 维**拼接**成 768 维。
- `c_proj` 是输出投影，把拼起来的多头结果再混合一遍。

> 💡 多头**不增加参数量**：`c_attn` 还是 `C→3C`，只是把 `3C` 在使用时切成多个头。
> 多头是"把同样的容量分配给多个子空间"，不是加参数。

<a id="5-3"></a>
## 5.3 Flash Attention：nanoGPT 的关键 infra 优化

[第 4 篇](04-自注意力.md#4-6) 说注意力**显存 ∝ T²**——因为要存那个 `T×T` 的注意力矩阵。
当 `T=1024` 时，每个头每个样本就是 1024×1024 ≈ 100 万个数，乘上 batch 和 head 数，显存压力巨大。

**Flash Attention** 是一个 IO-aware 的算法，核心思想：

> **永远不把完整的 `T×T` 矩阵写到显存（HBM）里。** 把 Q、K、V 切成小块（tile），
> 在 GPU 的高速片上缓存（SRAM）里**分块计算 + 在线 softmax**，边算边累加结果。

收益：

- **显存**：从 `O(T²)` 降到 `O(T)`（不存大矩阵）。
- **速度**：大幅减少对慢速显存 HBM 的读写——注意力是 **IO 受限**的，瓶颈在搬数据不在算。

> 🔬 为什么这样做数学结果不变？softmax 可以"分块在线累加"：维护一个运行中的最大值和分母，
> 每来一块就更新，最后得到的结果和一次性算完整矩阵**完全等价**。
> 这正是 [`learn/flash-attention`](https://github.com/Dao-AILab/flash-attention) 那个仓库实现的东西——
> 它是纯粹的系统优化，**不改变模型行为**。

<a id="5-4"></a>
## 5.4 nanoGPT 怎么用 Flash Attention

nanoGPT 不自己写 Flash kernel，而是调用 PyTorch 2.0 内置的 `scaled_dot_product_attention`
（它底层会自动选 Flash Attention 等高效 kernel）：

```python
self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')  # 检测 PyTorch>=2.0
...
if self.flash:
    y = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=None,
        dropout_p=self.dropout if self.training else 0,
        is_causal=True)        # ★ 直接告诉它用因果掩码，不用手动建下三角
else:
    # 回退到第 4 篇的手写实现（慢，且要自己存 T×T 矩阵）
    att = (q @ k.transpose(-2,-1)) * (1.0/math.sqrt(k.size(-1)))
    att = att.masked_fill(self.bias[:,:,:T,:T]==0, float('-inf'))
    att = F.softmax(att, dim=-1)
    ...
```

对比两个分支：

| | Flash 分支 | 手写分支 |
|---|-----------|---------|
| 因果掩码 | `is_causal=True` 一行搞定 | 手动建 `tril` buffer + `masked_fill` |
| `T×T` 矩阵 | 不显式构造，省显存 | 显式构造，吃显存 |
| 速度 | 快（"make GPU go brrrrr"，作者原话） | 慢 |
| 依赖 | PyTorch ≥ 2.0 | 任意版本 |

> 🎯 这是个教科书级的例子：**同一个数学公式，工程实现不同，性能差几倍。**
> 算法（公式）和 Infra（怎么在硬件上跑）是两层独立的优化空间——理解这一点，是从"会写模型"
> 到"会训练大模型"的关键一步。

<a id="summary"></a>
## 小结

- **多头**：把 `C` 维拆成 `H` 个 `dₖ=C/H` 维子空间，各自独立做注意力，再拼回——学多种关注模式，不加参数。
- 多头的 `view/transpose` 是把张量变成 `(B, nh, T, hs)`，让每个 (batch, head) 并行算注意力。
- **Flash Attention**：分块计算 + 在线 softmax，**不存 `T×T` 矩阵**，显存 `O(T²)→O(T)`、还更快，数学结果不变。
- nanoGPT 用 `F.scaled_dot_product_attention(..., is_causal=True)` 一行调用，自动走 Flash。

下一篇：把注意力包成一个完整的 Transformer 层——加上归一化、残差、MLP。

---

**🧭 继续阅读**：[← 上一篇](04-自注意力.md) · [📚 目录](README.md) · 下一篇：[Block：归一化·残差·MLP →](06-Block归一化残差MLP.md)

<sub>系列快速跳转：[1](01-语言模型与GPT基础.md) · [2](02-数据与分词.md) · [3](03-嵌入层.md) · [4](04-自注意力.md) · **5** · [6](06-Block归一化残差MLP.md) · [7](07-完整GPT架构与损失.md) · [8](08-优化AdamW与学习率.md) · [9](09-训练系统工程.md) · [10](10-推理生成与规模算力.md)</sub>

---

### 术语小抄
- **多头注意力 MHA**：并行的多个低维注意力。
- **head size `dₖ`**：每个头的维度 = `C/H`。
- **Flash Attention**：IO-aware 的分块注意力算法，省显存且快。
- **HBM / SRAM**：GPU 的大而慢显存 / 小而快片上缓存。
