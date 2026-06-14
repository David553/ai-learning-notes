# 优化：AdamW 与学习率调度

> 🤖 **从算法到 Infra 读透 GPT** 系列 · 第 8 / 10 篇 · 预计阅读 12 分钟
>
> 有了 loss，怎么更新一亿多个参数？这一篇讲优化算法本身：**AdamW 更新公式**、**权重衰减分组**、**学习率 warmup + 余弦退火**、**梯度裁剪**。对应 `model.py` 的 `configure_optimizers` 和 `train.py` 的 `get_lr` 及训练循环。

**🧭 系列导航**：[← 上一篇：完整 GPT 架构](07-完整GPT架构与损失.md) · [📚 目录](README.md) · 下一篇：[训练系统工程 →](09-训练系统工程.md)

---

## 📖 本篇目录

- [8.1 从 SGD 到 Adam](#8-1)
- [8.2 AdamW：解耦的权重衰减](#8-2)
- [8.3 权重衰减分组：谁该衰减](#8-3)
- [8.4 学习率调度：warmup + 余弦退火](#8-4)
- [8.5 梯度裁剪：防止爆炸](#8-5)
- [8.6 一次完整更新长什么样](#8-6)
- [小结](#summary)

---

<a id="8-1"></a>
## 8.1 从 SGD 到 Adam

最朴素的更新是 SGD：`θ ← θ − lr · g`（`g` 是梯度）。但对 Transformer 不够好——
不同参数的梯度尺度差很多，固定学习率难调。

**Adam** 的思路：给每个参数维护两个"滑动平均"，自适应地调整步长。

> 🔬 **Adam 更新公式**（第 `t` 步，对每个参数）：
> ```
> mₜ = β₁·m_{t-1} + (1−β₁)·gₜ          # 一阶矩：梯度的滑动平均（动量/方向）
> vₜ = β₂·v_{t-1} + (1−β₂)·gₜ²         # 二阶矩：梯度平方的滑动平均（尺度）
>
> m̂ₜ = mₜ / (1−β₁ᵗ)                    # 偏差修正（早期 m,v 偏小）
> v̂ₜ = vₜ / (1−β₂ᵗ)
>
> θₜ = θ_{t-1} − lr · m̂ₜ / (√v̂ₜ + ε)   # 更新：方向用 m̂，步长被 √v̂ 自适应缩放
> ```

直觉：

- `m`（动量）让更新方向更平滑、不被单个 batch 的噪声带偏。
- `v` 让**梯度大的参数步子小、梯度小的参数步子大**——这就是"自适应学习率"。

nanoGPT 的超参（`train.py`）：

```python
beta1 = 0.9    # β₁
beta2 = 0.95   # β₂（GPT 训练常用 0.95，比默认 0.999 小，对大 batch 更稳）
learning_rate = 6e-4
```

<a id="8-2"></a>
## 8.2 AdamW：解耦的权重衰减

**权重衰减（weight decay）** 是正则化：每步让参数稍微往 0 缩一点，防止过拟合、控制权重规模。

`AdamW` 里的 "W" = **Weight decay 解耦**。区别（🔬）：

```
传统 Adam（L2 正则混进梯度）:  g ← g + λθ，然后走 Adam   ← 衰减被 √v̂ 缩放，行为被污染
AdamW（解耦）:               先走 Adam，再单独 θ ← θ − lr·λ·θ   ← 衰减干净独立
```

AdamW 让权重衰减不受自适应学习率干扰，效果更好，是现代 LLM 标配。

<a id="8-3"></a>
## 8.3 权重衰减分组：谁该衰减，谁不该

[`configure_optimizers`](https://github.com/karpathy/nanoGPT/blob/master/model.py) 里一个重要细节——**不是所有参数都做权重衰减**：

```python
decay_params   = [p for n,p in param_dict.items() if p.dim() >= 2]   # 2D 张量：衰减
nodecay_params = [p for n,p in param_dict.items() if p.dim() <  2]   # 1D 张量：不衰减
optim_groups = [
    {'params': decay_params,   'weight_decay': weight_decay},  # 1e-1
    {'params': nodecay_params, 'weight_decay': 0.0},
]
```

规则：

- **2D 及以上的张量**（所有 `nn.Linear` 的权重矩阵、Embedding）→ **做**权重衰减。
  它们参与矩阵乘法，控制其规模有正则意义。
- **1D 张量**（所有 bias、LayerNorm 的 `γ/β`）→ **不**衰减。
  把它们往 0 拉没有正则意义，反而有害。

这是个被广泛采用的最佳实践，nanoGPT 用"维度 ≥2"这个简洁判据自动分组。

```python
# 还顺手启用 fused AdamW（CUDA 上把多个 kernel 融合，更快）
fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
use_fused = fused_available and device_type == 'cuda'
```

<a id="8-4"></a>
## 8.4 学习率调度：warmup + 余弦退火

学习率不是常数，而是随训练步数变化。[`get_lr`](https://github.com/karpathy/nanoGPT/blob/master/train.py) 实现三段式：

```python
def get_lr(it):
    # 1) 线性 warmup
    if it < warmup_iters:
        return learning_rate * (it+1) / (warmup_iters+1)
    # 2) 超过衰减步数后，固定最小学习率
    if it > lr_decay_iters:
        return min_lr
    # 3) 中间：余弦退火
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)   # 0→1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))                 # 1→0
    return min_lr + coeff * (learning_rate - min_lr)
```

三个阶段（默认 `warmup=2000`, `max_lr=6e-4`, `min_lr=6e-5`, `decay_iters=600000`）：

```
lr
6e-4 │      ___
     │    /     ‾‾‾――___
     │   /               ‾‾――__
6e-5 │  /                       ‾‾‾―――________
     └──┼─────────────────────────────────────► it
     warmup(2000)            余弦下降到 min_lr
```

- **Warmup（线性升）**：开头几千步从 ~0 线性升到峰值。防止训练初期参数还很乱时，大学习率把模型"打飞"。
- **余弦退火（cosine decay）**：`coeff = ½(1+cos(π·ratio))` 从 1 平滑降到 0，
  让学习率沿余弦曲线从峰值降到 `min_lr`。后期小学习率精细收敛。
- **min_lr**：地板，约 `max_lr/10`（Chinchilla 经验，见 [第 10 篇](10-推理生成与规模算力.md#10-7)）。

训练循环每步设置：

```python
lr = get_lr(iter_num) if decay_lr else learning_rate
for param_group in optimizer.param_groups:
    param_group['lr'] = lr
```

<a id="8-5"></a>
## 8.5 梯度裁剪：防止梯度爆炸

```python
if grad_clip != 0.0:
    scaler.unscale_(optimizer)                                   # 先还原真实梯度（见第9篇）
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)  # 裁剪
```

**梯度裁剪（gradient clipping）** 把所有梯度拼成一个大向量，算它的总范数（L2 norm），
如果超过阈值 `grad_clip=1.0` 就**整体等比例缩小**：

```
若 ‖g‖ > c:   g ← g · c / ‖g‖
```

作用：偶尔某个 batch 产生异常大的梯度（"梯度爆炸"），裁剪防止它把参数一步毁掉，稳住训练。

<a id="8-6"></a>
## 8.6 一次完整更新长什么样

把本篇和 [第 9 篇](09-训练系统工程.md) 的内容串起来，训练循环里**一次参数更新**是：

```python
for micro_step in range(gradient_accumulation_steps):   # 梯度累积 (第9篇)
    with ctx:                                            # 混合精度 (第9篇)
        logits, loss = model(X, Y)
        loss = loss / gradient_accumulation_steps
    X, Y = get_batch('train')                            # 异步预取下一批
    scaler.scale(loss).backward()                        # 反向传播，累加梯度
if grad_clip != 0.0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)  # 梯度裁剪 (本篇)
scaler.step(optimizer)    # AdamW 更新 (本篇)
scaler.update()
optimizer.zero_grad(set_to_none=True)   # 清空梯度，准备下一轮
```

本篇负责 `optimizer`（AdamW）、`lr`、`clip` 这几块；`scaler`、`ctx`、`micro_step` 是下一篇的工程内容。

<a id="summary"></a>
## 小结

- **AdamW** = Adam（用一阶矩 `m`、二阶矩 `v` 自适应调步长）+ **解耦的权重衰减**。
- 权重衰减**分组**：2D 权重衰减，1D 的 bias/LayerNorm 不衰减。
- 学习率 = **线性 warmup → 余弦退火 → min_lr**，公式 `coeff=½(1+cos(π·ratio))`。
- **梯度裁剪**按总范数把过大梯度等比缩小，防爆炸。

下一篇是纯 **Infra** 专场：混合精度、梯度累积、DDP、torch.compile——让大模型真的训得动、训得快。

---

**🧭 继续阅读**：[← 上一篇](07-完整GPT架构与损失.md) · [📚 目录](README.md) · 下一篇：[训练系统工程 →](09-训练系统工程.md)

<sub>系列快速跳转：[1](01-语言模型与GPT基础.md) · [2](02-数据与分词.md) · [3](03-嵌入层.md) · [4](04-自注意力.md) · [5](05-多头与FlashAttention.md) · [6](06-Block归一化残差MLP.md) · [7](07-完整GPT架构与损失.md) · **8** · [9](09-训练系统工程.md) · [10](10-推理生成与规模算力.md)</sub>

---

### 术语小抄
- **Adam / AdamW**：自适应学习率优化器；W 表示解耦权重衰减。
- **β₁/β₂**：一阶/二阶矩的滑动平均系数。
- **weight decay 权重衰减**：把参数往 0 拉的正则。
- **warmup / cosine decay**：学习率先升后按余弦降。
- **gradient clipping 梯度裁剪**：限制梯度范数防爆炸。
