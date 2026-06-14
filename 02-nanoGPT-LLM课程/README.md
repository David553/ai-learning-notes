# nanoGPT 深入课程：从算法到 Infra

> 写给：想**真正搞懂** GPT 是怎么实现和训练的人。本课程基于 Karpathy 的
> [nanoGPT](https://github.com/karpathy/nanoGPT) 源码，逐行拆解，**不回避数学公式、模型架构和工程细节**。
>
> 目标：读完之后，你能完整解释 `model.py` 和 `train.py` 的每一行，理解每个公式的来历，
> 也能讲清楚混合精度、梯度累积、DDP、Flash Attention、MFU 这些工程概念。

---

## 为什么是 nanoGPT

nanoGPT 是学习 LLM 实现的**黄金教材**：

- **极简**：整个 GPT 模型定义只有 [`model.py`](../model.py) 一个文件、约 330 行。
- **完整**：从数据准备、训练、分布式、混合精度到推理生成，工业级该有的都有。
- **真实**：能真正复现 GPT-2 (124M)，不是玩具。

它没有被各种框架抽象层包裹，所以是**把算法和工程同时看清楚**的最佳对象。

---

## 课程地图（10 节）

课程分三段：**算法与架构（1–7）→ 优化算法（8）→ 系统工程（9）→ 推理与规模（10）**。
建议按顺序学，每节都建立在前一节之上。

| # | 课程 | 核心内容 | 关键公式/概念 |
|---|------|---------|--------------|
| 1 | [语言模型与 GPT 基础](01-语言模型与GPT基础.md) | 自回归建模、训练目标、文件结构 | `P(x)=∏P(xₜ\|x_<ₜ)`、交叉熵、困惑度 |
| 2 | [数据与分词](02-数据与分词.md) | BPE/字符级、bin 文件、批次采样 | tiktoken、memmap、`get_batch` |
| 3 | [嵌入层与序列表示](03-嵌入层.md) | token/位置嵌入、权重共享 | `wte`、`wpe`、weight tying |
| 4 | [自注意力机制（数学核心）](04-自注意力.md) | QKV、缩放点积注意力、因果掩码 | `softmax(QKᵀ/√dₖ)V`、`O(T²)` |
| 5 | [多头注意力与 Flash Attention](05-多头与FlashAttention.md) | 多头张量操作、IO-aware 注意力 | 多头拆/合、`scaled_dot_product_attention` |
| 6 | [Block：归一化·残差·MLP](06-Block归一化残差MLP.md) | Pre-LN、残差、FFN、初始化 | LayerNorm、`x+f(x)`、`std=0.02/√(2L)` |
| 7 | [完整 GPT 架构与损失](07-完整GPT架构与损失.md) | 前向全流程、loss、参数量 | cross-entropy、参数量推导 |
| 8 | [优化：AdamW 与学习率调度](08-优化AdamW与学习率.md) | AdamW 更新、warmup+cosine、裁剪 | Adam 更新式、解耦 weight decay |
| 9 | [训练系统工程](09-训练系统工程.md) | 混合精度、梯度累积、DDP、compile | autocast/GradScaler、all-reduce |
| 10 | [推理生成与规模算力](10-推理生成与规模算力.md) | 采样、temperature/top-k、MFU | `6N+12LHQT`、FLOPs/参数量估算 |

---

## 先看一张总览图

```
                   ┌──────────────── train.py（训练驱动） ───────────────┐
                   │  数据→批次  混合精度  梯度累积  DDP  AdamW  LR调度    │  ← 第 2,8,9 课
                   └───────────────────────┬─────────────────────────────┘
                                           │ 调用
                                           ▼
   idx (B,T) ──► [wte + wpe] ──► [ Block ×12 ] ──► [ln_f] ──► [lm_head] ──► logits (B,T,V)
                   嵌入(第3课)      ▲                                          │
                                   │                                          ▼
                          每个 Block：                              cross_entropy(第7课)
                          ln→attn→+残差                                      │
                          ln→mlp →+残差                                       ▼
                          (第4,5,6课)                                     loss → backward
```

推理时（第 10 课）：把上面的 forward 反复跑，每次取最后一个位置的 logits 采样下一个 token。

---

## 数学记号约定

| 记号 | 含义 | 代码里对应 |
|------|------|-----------|
| `B` | batch size（批大小） | `batch_size` |
| `T` | 序列长度 / 上下文长度 | `block_size` |
| `C` 或 `d` | 嵌入维度 | `n_embd` (=768) |
| `L` | Transformer 层数 | `n_layer` (=12) |
| `H` | 注意力头数 | `n_head` (=12) |
| `dₖ`=`C/H` | 每个头的维度 (head size) | `n_embd // n_head` (=64) |
| `V` | 词表大小 | `vocab_size` (=50304) |

> 公式写法：关键等式放在代码块里用易读的 ASCII 形式（在任何地方都能正常显示），
> 行内符号用 `等宽字体`。需要严谨推导的放"🔬 深入"小节，可按需跳过。

---

## 配套源码

| 文件 | 作用 | 主要在哪几课讲 |
|------|------|--------------|
| [`model.py`](../model.py) | GPT 模型全部定义 | 3,4,5,6,7,10 |
| [`train.py`](../train.py) | 训练循环 + 工程 | 2,8,9 |
| [`sample.py`](../sample.py) | 推理采样 | 10 |
| [`configurator.py`](../configurator.py) | 极简配置覆盖 | 9 |
| [`data/*/prepare.py`](../data) | 数据预处理 | 2 |
| `bench.py` / `transformer_sizing.ipynb` | 基准与规模估算 | 10 |

开始吧 → [第 1 课：语言模型与 GPT 基础](01-语言模型与GPT基础.md)
