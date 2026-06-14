# Block：归一化、残差、MLP

> 🤖 **从算法到 Infra 读透 GPT** 系列 · 第 6 / 10 篇 · 预计阅读 11 分钟
>
> 注意力只是 Transformer Block 的一半。这一篇讲另一半：**LayerNorm（归一化）**、**残差连接**、**MLP（前馈网络）**，怎么组装成一个 `Block`，还有一个容易忽略但很重要的**特殊初始化**。对应 `model.py` 的 `LayerNorm`、`MLP`、`Block`。

**🧭 系列导航**：[← 上一篇：多头与 Flash Attention](05-多头与FlashAttention.md) · [📚 目录](README.md) · 下一篇：[完整 GPT 架构与损失 →](07-完整GPT架构与损失.md)

---

## 📖 本篇目录

- [6.1 一个 Block 的结构（Pre-LN）](#6-1)
- [6.2 LayerNorm：稳定训练的归一化](#6-2)
- [6.3 残差连接：让梯度流得动](#6-3)
- [6.4 Pre-LN vs Post-LN](#6-4)
- [6.5 MLP / 前馈网络](#6-5)
- [6.6 残差投影的特殊初始化](#6-6)
- [小结](#summary)

---

<a id="6-1"></a>
## 6.1 一个 Block 的结构（Pre-LN）

先看全貌，[`Block.forward`](https://github.com/karpathy/nanoGPT/blob/master/model.py) 只有两行：

```python
def forward(self, x):
    x = x + self.attn(self.ln_1(x))   # 子层1：归一化 → 注意力 → 残差相加
    x = x + self.mlp(self.ln_2(x))    # 子层2：归一化 → MLP   → 残差相加
    return x
```

每个 Block = **两个子层**，每个子层都是同一个模式：

```
x ──► LayerNorm ──► 子层(attn 或 mlp) ──► (+) ──► 输出
│                                          ▲
└──────────────── 残差直连 ─────────────────┘
```

这个"先归一化再进子层"的写法叫 **Pre-LN（pre-normalization）**——[6.4](#6-4) 讲为什么。

<a id="6-2"></a>
## 6.2 LayerNorm：稳定训练的归一化

```python
class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)
```

**LayerNorm 数学**：对每个 token 的特征向量（`C` 维），减均值、除标准差，再缩放平移：

```
            x − μ
LN(x) = γ · ─────── + β        （μ, σ 是这个向量自己的均值/标准差）
            √(σ²+ε)
```

- `μ, σ²`：对**这一个 token 的 C 个特征**算的均值和方差（不跨 batch、不跨位置）。
- `γ`（weight）、`β`（bias）：可学习的缩放和平移，让网络能恢复需要的尺度。
- `ε=1e-5`：防止除以 0。

作用：把每层的激活值拉到稳定的分布，**避免数值爆炸/消失**，让深层网络训得动、训得快。

> nanoGPT 的 `bias` 可关：GPT-2 用 `bias=True`；nanoGPT 默认 `bias=False`，
> 作者说"略好且更快"——少一组参数、少一点计算。
> （注意 LayerNorm 是逐 token 归一化，不是 BatchNorm 那种跨 batch——语言模型里序列长度可变，
> 跨 batch 统计不稳定，所以用 LayerNorm。）

<a id="6-3"></a>
## 6.3 残差连接：让梯度流得动

`x = x + 子层(x)` 里的 `x +` 就是**残差连接（residual connection）**。

为什么关键？想象 12 层（甚至 96 层）堆叠，梯度反向传播要穿过所有层，容易**梯度消失**。
残差提供一条"高速公路"：

```
x ──┬──────────────────────────► (+) ──►
    └──► 子层(可能学到的修正) ─────┘
```

- 子层学的是"在 x 基础上的**增量修正**"，而不是从零重建。
- 反向传播时，梯度可以**直接顺着 `+` 那条路无损地流回去**（这条路的导数是 1），不被层层削弱。

这是能训练很深网络的根本前提（ResNet 的核心思想，Transformer 沿用）。

> 🔗 姊妹系列里 [Ideogram 4 的 DiT Block](../01-Ideogram4-文生图课程/05-单流DiT.md#5-4) 也是
> `x = x + gate·子层(...)` 的残差结构——这个模式在所有 Transformer 里通用。

<a id="6-4"></a>
## 6.4 Pre-LN vs Post-LN

把归一化放在子层**前面**（Pre-LN，nanoGPT/GPT-2）还是**后面**（Post-LN，原始 Transformer）？

```
Post-LN（原版）:  x = LN(x + 子层(x))        ← 归一化在残差之后
Pre-LN（nanoGPT）: x = x + 子层(LN(x))        ← 归一化在子层之前
```

Pre-LN 的好处：残差那条"高速公路"是**干净的、没被 LN 干扰的**，梯度更稳定，
深层模型**不需要复杂的学习率 warmup 也能训**（虽然 nanoGPT 仍用 warmup，见 [第 8 篇](08-优化AdamW与学习率.md#8-4)）。
现代 LLM 基本都用 Pre-LN。

注意 nanoGPT 在所有 Block 之后还有一个最终归一化 `ln_f`（[第 7 篇](07-完整GPT架构与损失.md)）。

<a id="6-5"></a>
## 6.5 MLP / 前馈网络：逐位置的"深加工"

注意力负责"token 之间交换信息"，MLP 负责"每个 token 各自深加工"：

```python
class MLP(nn.Module):
    def __init__(self, config):
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd)   # 升维 C → 4C
        self.gelu   = nn.GELU()                                     # 非线性激活
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)   # 降维 4C → C
        self.dropout = nn.Dropout(config.dropout)
    def forward(self, x):
        x = self.c_fc(x); x = self.gelu(x); x = self.c_proj(x); x = self.dropout(x)
        return x
```

结构：`C → 4C →（GELU）→ C`。

- **先升维到 4 倍再降回**：中间的宽层给模型更大的"加工空间"。`4×` 是 GPT 系列的惯例比例。
- **GELU 激活**：Gaussian Error Linear Unit，平滑版 ReLU。
  ```
  GELU(x) = x · Φ(x)     （Φ 是标准正态分布的累积分布函数 CDF）
  ```
  直觉：比 ReLU 更平滑，负值不是硬截断为 0，而是平滑过渡，实践中效果更好。
- **逐位置独立**：MLP 对每个 token 向量单独作用，位置之间不交互（交互全靠注意力）。

MLP 是参数大头：`c_fc` 是 `C×4C`、`c_proj` 是 `4C×C`，每个 Block 的 MLP 约 `8C²` 参数
（[第 7 篇](07-完整GPT架构与损失.md#7-4) 算总账时用）。

> 一个有用的直觉：注意力（"混合信息"）+ MLP（"加工信息"）交替堆叠，是 Transformer 表达能力的来源。
> 有研究认为 MLP 层是模型存储"事实知识"的主要地方。

<a id="6-6"></a>
## 6.6 一个容易忽略的细节：残差投影的特殊初始化

`GPT.__init__` 里有这么一段：

```python
for pn, p in self.named_parameters():
    if pn.endswith('c_proj.weight'):
        torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))
```

普通权重初始化用 `std=0.02`，但**每个子层输出端的 `c_proj`**（attention 和 MLP 的输出投影）
用更小的 `std = 0.02/√(2L)`（`L` 是层数，`2` 是每层两个子层）。

为什么？🔬 残差是不断**累加**的：`x = x + 子层1 + 子层2 + ...`。如果每个子层输出方差都是 1，
加了 `2L` 个之后方差会涨到 `2L`，越深越炸。把输出投影初始化缩小 `√(2L)` 倍，
让累加后的方差保持稳定。这是 GPT-2 论文提出的技巧，对深层模型的稳定训练很重要。

其余初始化（`_init_weights`）：Linear 权重 `N(0, 0.02)`、bias 置 0、Embedding `N(0, 0.02)`。

<a id="summary"></a>
## 小结

- 一个 **Block** = 两个子层（注意力 + MLP），每个都是 `x = x + 子层(LN(x))`（**Pre-LN + 残差**）。
- **LayerNorm**：对每个 token 的特征做标准化 `γ(x−μ)/√(σ²+ε)+β`，稳定训练。
- **残差连接**：给梯度一条无损高速路，是能训深网络的关键。
- **MLP**：`C→4C→GELU→C`，逐位置深加工，是参数大头。
- **特殊初始化**：残差输出投影 `c_proj` 用 `std=0.02/√(2L)`，防止残差累加导致方差爆炸。

下一篇：把嵌入、注意力、Block 全部组装成完整的 `GPT`，走一遍 forward，算出 loss，并把参数量算到 124M。

---

**🧭 继续阅读**：[← 上一篇](05-多头与FlashAttention.md) · [📚 目录](README.md) · 下一篇：[完整 GPT 架构与损失 →](07-完整GPT架构与损失.md)

<sub>系列快速跳转：[1](01-语言模型与GPT基础.md) · [2](02-数据与分词.md) · [3](03-嵌入层.md) · [4](04-自注意力.md) · [5](05-多头与FlashAttention.md) · **6** · [7](07-完整GPT架构与损失.md) · [8](08-优化AdamW与学习率.md) · [9](09-训练系统工程.md) · [10](10-推理生成与规模算力.md)</sub>

---

### 术语小抄
- **LayerNorm**：逐 token 特征归一化。
- **残差连接**：`x + f(x)`，梯度高速公路。
- **Pre-LN / Post-LN**：归一化在子层前 / 后。
- **MLP / FFN**：前馈网络，`C→4C→C` + GELU。
- **GELU**：平滑版激活函数。
