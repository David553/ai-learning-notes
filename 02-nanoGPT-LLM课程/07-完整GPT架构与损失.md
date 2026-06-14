# 完整 GPT 架构与损失

> 🤖 **从算法到 Infra 读透 GPT** 系列 · 第 7 / 10 篇 · 预计阅读 11 分钟
>
> 零件齐了（嵌入、注意力、Block）。这一篇把它们组装成完整的 `GPT`，走一遍 `forward`，算出 loss，并把**参数量**精确算到 124M。对应 `model.py` 的 `GPT` 类。

**🧭 系列导航**：[← 上一篇：Block 归一化·残差·MLP](06-Block归一化残差MLP.md) · [📚 目录](README.md) · 下一篇：[优化：AdamW 与学习率 →](08-优化AdamW与学习率.md)

---

## 📖 本篇目录

- [7.1 GPT 的整体结构](#7-1)
- [7.2 forward 全流程逐行](#7-2)
- [7.3 损失：交叉熵的代码形态](#7-3)
- [7.4 参数量精确推导（→124M）](#7-4)
- [7.5 加载预训练 GPT-2](#7-5)
- [小结](#summary)

---

<a id="7-1"></a>
## 7.1 GPT 的整体结构

```python
self.transformer = nn.ModuleDict(dict(
    wte  = nn.Embedding(config.vocab_size, config.n_embd),   # token 嵌入  (第3篇)
    wpe  = nn.Embedding(config.block_size, config.n_embd),   # 位置嵌入   (第3篇)
    drop = nn.Dropout(config.dropout),
    h    = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),  # L 个 Block (第4-6篇)
    ln_f = LayerNorm(config.n_embd, bias=config.bias),       # 最终归一化
))
self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)  # 输出层 C→V
self.transformer.wte.weight = self.lm_head.weight            # 权重共享 (第3篇)
```

画出来：

```
idx (B,T) 整数
   │ wte + wpe
   ▼
x (B,T,C) ──► Block₁ ──► Block₂ ──► ... ──► Block_L ──► ln_f ──► lm_head ──► logits (B,T,V)
              └──────── 每个 Block：Pre-LN+attn+残差, Pre-LN+mlp+残差 ────────┘
```

<a id="7-2"></a>
## 7.2 forward 全流程逐行

```python
def forward(self, idx, targets=None):
    b, t = idx.size()
    assert t <= self.config.block_size              # 序列不能超过最大上下文
    pos = torch.arange(0, t, device=device)         # 位置编号 [0..t-1]

    tok_emb = self.transformer.wte(idx)             # (B,T,C) 内容
    pos_emb = self.transformer.wpe(pos)             # (T,C)   位置
    x = self.transformer.drop(tok_emb + pos_emb)    # 相加 (第3篇)

    for block in self.transformer.h:                # 过 L 个 Block (第4-6篇)
        x = block(x)
    x = self.transformer.ln_f(x)                    # 最终归一化

    if targets is not None:                         # 训练：算所有位置的 logits + loss
        logits = self.lm_head(x)                                  # (B,T,V)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                               targets.view(-1), ignore_index=-1)
    else:                                           # 推理：只算最后一个位置（省算力）
        logits = self.lm_head(x[:, [-1], :])                      # (B,1,V)
        loss = None
    return logits, loss
```

两个关键分支：

- **训练（有 targets）**：对**所有 T 个位置**算 logits 和 loss
  （呼应 [第 1 篇](01-语言模型与GPT基础.md#1-5)"一次并行预测所有位置"）。
- **推理（无 targets）**：只对**最后一个位置**算 logits——因为生成时只关心"下一个 token"，
  其余位置白算。这是个实在的推理加速（注释里叫 "mini-optimization"），[第 10 篇](10-推理生成与规模算力.md) 会用到。

<a id="7-3"></a>
## 7.3 损失：交叉熵的代码形态

```python
loss = F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-1)
```

- `logits` 形状 `(B,T,V)` → `view(-1, V)` 拉平成 `(B·T, V)`：把所有位置当独立样本。
- `targets` 形状 `(B,T)` → `view(-1)` 拉平成 `(B·T,)`：每个位置的真实下一个 token。
- `F.cross_entropy` 内部 = `log_softmax` + 负对数似然，正是 [第 1 篇](01-语言模型与GPT基础.md#1-2) 的 `ℓ = −log P(真实token)`。
- `ignore_index=-1`：标成 `-1` 的位置不算 loss（用于 padding 等，nanoGPT 预训练里一般用不到）。

最终 `loss` 是一个标量（所有位置的平均交叉熵），`backward()` 就从它开始（[第 8 篇](08-优化AdamW与学习率.md)）。

<a id="7-4"></a>
## 7.4 参数量精确推导（→ 124M）

以 GPT-2 (124M) 配置：`C=768, L=12, H=12, V=50304, T=1024`。

**每个 Block 的参数**（忽略 LayerNorm 的少量参数和 bias）：

```
注意力:  c_attn (C×3C) + c_proj (C×C)  = 3C² + C²   = 4C²
MLP:     c_fc  (C×4C)  + c_proj (4C×C) = 4C² + 4C²  = 8C²
每层合计 ≈ 12C²
```

代入 `C=768`：`12 × 768² ≈ 7.08 M / 层`。12 层：`≈ 85 M`。

**嵌入参数**：

```
wte: V×C = 50304×768 ≈ 38.6 M   （与 lm_head 共享，算一份）
wpe: T×C = 1024×768  ≈ 0.79 M
```

**总计**：`85M（Block）+ 38.6M（wte）+ 0.8M（wpe）≈ 124 M` ✓ —— 这就是 "GPT-2 124M" 的来历。

`get_num_params(non_embedding=True)` 报告"非嵌入参数"时会减掉 `wpe`（约 0.79M），
但**保留 `wte`**（因为它共享给 lm_head，是真正参与计算的权重），所以报告约 `124−0.8 ≈ 123.6M`。

> 📌 一个常用的近似：Transformer **非嵌入参数 `N ≈ 12 · L · C²`**。
> 记住它——[第 10 篇估算 FLOPs](10-推理生成与规模算力.md#10-5) 时直接用这个 `N`。

<a id="7-5"></a>
## 7.5 加载预训练 GPT-2（from_pretrained）

`from_pretrained` 能直接把 HuggingFace 的 GPT-2 权重搬进 nanoGPT 的结构：

```python
config_args = {'gpt2': dict(n_layer=12, n_head=12, n_embd=768), ...}[model_type]
model = GPT(GPTConfig(**config_args))   # 建一个同构的空模型
model_hf = GPT2LMHeadModel.from_pretrained(model_type)  # 加载 HF 权重
# 逐个 copy，注意有几个权重要转置：
transposed = ['attn.c_attn.weight','attn.c_proj.weight','mlp.c_fc.weight','mlp.c_proj.weight']
```

那几个权重要 `.t()` 转置，是因为 OpenAI 原版用的是 `Conv1D` 模块，权重布局和标准 `nn.Linear`
正好转置。读懂这个细节，你就理解了"模型结构等价但权重格式可能不同"这件工程上的常见坑。

> 还有个 `crop_block_size` 做"模型手术"：加载了上下文 1024 的 GPT-2，但只想用 256 的上下文，
> 就把位置嵌入 `wpe` 和因果掩码裁短。直接改 `nn.Parameter`，体现 PyTorch 的灵活性。

<a id="summary"></a>
## 小结

- GPT = `嵌入 → L×Block → ln_f → lm_head`，配合权重共享。
- `forward` 训练时算**所有位置**的 loss，推理时只算**最后位置**（加速）。
- loss = `F.cross_entropy(logits, targets)`，正是第 1 篇的交叉熵。
- 参数量：每层 `≈12C²`，总 `≈12·L·C² + 嵌入`，GPT-2 配置算出来正好 **124M**。
- `from_pretrained` 能搬 GPT-2 权重（注意 Conv1D 权重要转置）。

模型搭完、loss 有了。下一篇进入**优化**：这一亿多参数到底怎么更新——AdamW 和学习率调度。

---

**🧭 继续阅读**：[← 上一篇](06-Block归一化残差MLP.md) · [📚 目录](README.md) · 下一篇：[优化：AdamW 与学习率调度 →](08-优化AdamW与学习率.md)

<sub>系列快速跳转：[1](01-语言模型与GPT基础.md) · [2](02-数据与分词.md) · [3](03-嵌入层.md) · [4](04-自注意力.md) · [5](05-多头与FlashAttention.md) · [6](06-Block归一化残差MLP.md) · **7** · [8](08-优化AdamW与学习率.md) · [9](09-训练系统工程.md) · [10](10-推理生成与规模算力.md)</sub>

---

### 术语小抄
- **lm_head**：把隐藏向量映射到词表分数的输出层。
- **logits**：未归一化的预测分数，softmax 前。
- **cross_entropy**：分类损失 = log_softmax + 负对数似然。
- **N（非嵌入参数量）**：≈ `12·L·C²`，估算算力的关键量。
