# 单流 DiT：模型的大脑

> 🎨 **从零看懂文生图模型** 系列 · 第 5 / 9 篇 · 预计阅读 11 分钟
>
> 前面反复说的"预测速度 v"，到底是谁在预测？就是这一篇的主角——单流 Diffusion Transformer。这是 Ideogram 4 唯一真正"训练出来"的核心，也是参数最多（9.3B）的地方。本篇偏架构，但我们一块块拆。

**🧭 系列导航**：[← 上一篇：文本编码器](04-文本编码器.md) · [📚 目录](README.md) · 下一篇：[采样与 CFG →](06-采样与CFG.md)

---

## 📖 本篇目录

- [5.1 先回顾它的工作](#5-1)
- [5.2 什么是 Transformer / DiT](#5-2)
- [5.3 灵魂设计：单流（single-stream）](#5-3)
- [5.4 一个 Block 里有什么](#5-4)
- [5.5 数据在 DiT 里走一遍](#5-5)
- [5.6 规格速查](#5-6)
- [小结](#summary)

---

<a id="5-1"></a>
## 5.1 先回顾它的工作

每一步去噪（[第 3 篇](03-flow-matching.md)），DiT 接收三样东西：

- **当前的半成品图**（带噪声的隐向量 `z_t`）
- **当前时间 `t`**（多脏，见 [第 2 篇](02-扩散模型直觉.md#2-4)）
- **文字特征**（[第 4 篇](04-文本编码器.md) 产出的 53248 维语义向量）

然后输出：**速度 `v`**（这步该往哪走）。

它就是一个"被反复调用"的函数。生成一张图要调它几十次（每个采样步一次，甚至两次，见 [第 6 篇](06-采样与CFG.md)）。

<a id="5-2"></a>
## 5.2 什么是 Transformer / DiT

**Transformer** 是现在几乎所有大模型（GPT、Qwen……）的基础结构，核心是**注意力机制（attention）**：
序列里每个元素都能"看"其他所有元素，自己决定该关注谁、关注多少。

> 🔗 想深入理解注意力的数学（QKV、`softmax(QKᵀ/√dₖ)V`），可以看姊妹系列
> [nanoGPT 第 4 篇·自注意力](../02-nanoGPT-LLM课程/04-自注意力.md)，那里有完整推导。本篇只用直觉。

**DiT = Diffusion Transformer**：把 Transformer 用来做扩散/Flow Matching 的去噪网络。
传统扩散模型用的是 U-Net（一种卷积网络），DiT 把它换成了 Transformer，扩展性和效果更好。

<a id="5-3"></a>
## 5.3 灵魂设计：单流（single-stream）

这是 Ideogram 4 架构上最关键的选择。

很多文生图模型是**双流（two-stream）**的：文字走一条分支、图像走另一条分支，偶尔交互一下。

Ideogram 4 是**单流（single-stream）**：把**文字 token 和图像 token 拼成一条长序列**，
从头到尾过**同一套**网络层。

```
一条序列（拼在一起）：

  ┌───────────────────┬────────────────────────┐
  │   文字 token       │    图像 latent token    │
  │   (最多 2048)      │    (grid_h × grid_w)    │
  └───────────────────┴────────────────────────┘
        ▲                       ▲
   来自 Qwen3-VL          带噪声的隐向量 z_t
```

**好处**：因为它们在同一序列里，每一层的注意力都能让**文字和图像深度互相"看"**——
"巫师帽"这个词可以直接影响猫头顶那块图像区域，而且这种交互发生在**每一层**，不是偶尔。

> 🔧 **怎么区分谁是文字、谁是图像？** 代码用一个 `indicator`（指示器）标记每个 token 的身份：
> `LLM_TOKEN_INDICATOR=3` 是文字，`OUTPUT_IMAGE_INDICATOR=2` 是图像（见 `constants.py`）。
> 此外因为一个 batch 里不同 prompt 长度不同，代码用**左 padding** 对齐，并用 `segment_ids`
> 标记哪些位置是真实样本、哪些是 padding，注意力时只在同一段内计算——这些细节都在
> [`_build_inputs`](https://github.com/ideogram-oss/ideogram4/blob/main/src/ideogram4/pipeline_ideogram4.py) 里。

<a id="5-4"></a>
## 5.4 一个 Block 里有什么

DiT 有 **34 个**这样的 block 串起来。每个 block（代码里的 `Ideogram4TransformerBlock`）有三个关键部件：

### ① 自注意力（QK-RMSNorm + 3D MRoPE）

- **注意力**：让序列里每个 token 关注相关的其他 token。
- **QK-RMSNorm**：对注意力的 Q、K 做一种归一化，让训练数值更稳。
- **3D MRoPE（多模态旋转位置编码）**：告诉模型每个 token 的"位置"。
  - 文字 token：用一维位置（第几个词）。
  - 图像 token：用三维位置 `(时间, 高, 宽)`——因为图是二维网格，要告诉模型"这一格在第几行第几列"。
  - 妙处：文字和图像**共用同一套位置坐标系**，单流序列里大家位置可比。

### ② SwiGLU 前馈网络（MLP）

每个 token 各自过一个小型全连接网络做"深加工"。用的是 **SwiGLU**（一种带门控的激活），
比普通 MLP 表现更好。中间维度 12288。

### ③ AdaLN：把"时间 t"注入每一层

还记得 [第 2 篇](02-扩散模型直觉.md#2-4) 说"模型每步要知道现在多脏"吗？就靠它实现。

- 把时间 `t` 编码成一个向量。
- 在每个 block 里，用这个向量生成一组 **scale（缩放）和 gate（门控）** 参数。
- 这组参数去调制（modulate）该层的计算——相当于每一层都被悄悄告知："现在 t=0.7，按这个噪声水平处理。"

代码里这几行就是 AdaLN 的核心（`Ideogram4TransformerBlock.forward`）：

```python
scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)   # 从 t 算出 4 组参数
...
x = x + gate_msa * attn_out      # 注意力输出按 gate 调制后加回（残差）
x = x + gate_mlp * mlp_out       # MLP 输出同理
```

> 注意这里的 `x = x + ...`——这是**残差连接**。它和 LayerNorm 是所有 Transformer 的标配，
> 想深入可看 [nanoGPT 第 6 篇](../02-nanoGPT-LLM课程/06-Block归一化残差MLP.md)。

<a id="5-5"></a>
## 5.5 数据在 DiT 里走一遍

对照源码 [`modeling_ideogram4.py`](https://github.com/ideogram-oss/ideogram4/blob/main/src/ideogram4/modeling_ideogram4.py)
的 `Ideogram4Transformer.forward`，整体流程：

```
1. 图像噪声 z_t  ──input_proj──►   投影到 4608 维
2. 文字特征      ──llm_cond_proj──► 也投影到 4608 维
3. 两者相加，拼成一条序列 h
4. 加上"这是图像 token"的标记 embedding
5. 算好 3D 位置编码 (cos, sin)
6. for 34 层：  h = block(h, 位置编码, AdaLN(t))   ← 反复深加工
7. final_layer：把 h 投影回 128 维 → 输出速度 v
```

整套 forward 跑完，就得到了这一步的速度 `v`。采样器拿着它走一步（[下一篇](06-采样与CFG.md)）。

<a id="5-6"></a>
## 5.6 规格速查（来自 `Ideogram4Config`）

| 配置 | 值 | 含义 |
|------|----|----|
| emb_dim | 4608 | 网络内部每个 token 的维度 |
| num_layers | 34 | 多少个 Transformer block |
| num_heads | 18 | 注意力的"头"数 |
| intermediate_size | 12288 | MLP 中间层维度 |
| in_channels | 128 | 图像 latent 每格的通道数 |
| rope_theta | 5,000,000 | 位置编码的一个超参 |
| mrope_section | (24,20,20) | 3D 位置编码在 时/高/宽 上的维度分配 |

<a id="summary"></a>
## 小结

- DiT 是被反复调用的"去噪大脑"，输入 半成品图 + 时间 + 文字，输出速度 `v`。
- **单流**：文字和图像拼成一条序列过同一网络，每层都深度交互——Ideogram 4 的灵魂设计。
- 每个 Block 三件套：**注意力（QK-RMSNorm + 3D MRoPE）**、**SwiGLU MLP**、**AdaLN（注入时间 t）**。
- 共 34 层、9.3B 参数，是整个模型唯一训练出来的核心。

下一篇：有了能预测速度的大脑，我们回到"生成"层面，看完整的**采样循环**怎么转，
以及一个让模型更"听话"的关键技巧 **CFG**。

---

**🧭 继续阅读**：[← 上一篇](04-文本编码器.md) · [📚 目录](README.md) · 下一篇：[采样与 CFG：噪声怎么变成图 →](06-采样与CFG.md)

<sub>系列快速跳转：[1](01-文生图是个什么问题.md) · [2](02-扩散模型直觉.md) · [3](03-flow-matching.md) · [4](04-文本编码器.md) · **5** · [6](06-采样与CFG.md) · [7](07-VAE与隐空间.md) · [8](08-JSON-Prompt.md) · [9](09-代码导读.md)</sub>

---

### 术语小抄
- **Transformer / 注意力**：让序列元素互相关注的网络结构。
- **DiT**：用 Transformer 做的扩散去噪网络。
- **单流 / 双流**：文字图像是否走同一套网络。
- **位置编码 / RoPE**：告诉模型每个 token 的位置。
- **AdaLN**：把时间 t（噪声水平）注入每一层的机制。
- **SwiGLU**：一种效果好的前馈网络激活方式。
