# AI 学习笔记 · 课程合集

从源码出发，把 AI 模型"读透"的中文学习课程。每套课程都基于真实开源项目的代码逐行拆解，
力求把**算法原理、数学公式、模型架构、工程实现**讲清楚。

## 📚 课程列表

### [01 · Ideogram 4 文生图课程](01-Ideogram4-文生图课程/README.md)

面向**完全不了解扩散模型**的初学者，从"一句话怎么变成一张图"讲起，逐步建立对
**扩散 / flow matching / DiT / VAE / CFG** 的直觉，最后落到 [Ideogram 4](https://github.com/ideogram-oss/ideogram4) 的源码。

- 风格：直觉优先、少公式、多比喻
- 共 10 篇（含技术报告存档）
- 适合：想搞懂现代文生图模型怎么工作的人

### [02 · nanoGPT / LLM 课程](02-nanoGPT-LLM课程/README.md)

从**算法到 Infra** 深入拆解 Karpathy 的 [nanoGPT](https://github.com/karpathy/nanoGPT)，
逐行讲透 `model.py` 和 `train.py`，**不回避数学公式与工程细节**。

- 风格：严谨、含数学推导、对照源码
- 共 10 节：语言模型基础 → 注意力 → Transformer → AdamW/学习率 → 混合精度/DDP → 推理与 scaling
- 适合：想真正理解 GPT 实现与训练系统的人

## 说明

- 课程内容为个人学习整理，基于各开源项目的公开代码与文档；版权归原项目所有。
- 公式在 Markdown 代码块里以 ASCII 形式书写，确保在 GitHub 等任意环境正常显示。
