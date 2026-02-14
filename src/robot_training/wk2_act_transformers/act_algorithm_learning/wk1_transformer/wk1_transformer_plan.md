# Week 1 Implementation Plan: Transformer 祛魅 (The Mechanics of Attention)

> **核心哲学**: Don't memorize, derive. Code > Math. Shape Analysis is King.

这个计划将帮助你通过**写代码**来真正理解 Transformer 的核心——Self-Attention，为后续阅读 ACT 源码打下坚实基础。

## 0. 环境准备 (Prerequisites)

- [ ] 本地 Python 环境或 Google Colab
- [ ] 安装 PyTorch: `uv pip install torch numpy matplotlib`

## 1. Tensor “物理定律” 训练 (Tensor Gym)

**目标**: 能够像呼吸一样自然地操作 `(Batch, Time, Channel)` 维度。

- **实施文件**: 创建 `wk1_step1_tensor_gym.py`
- **任务清单**:
    - [ ] **初始化**: 创建一个随机 Tensor `x`，形状为 `(4, 10, 64)`。
        - 含义: Batch=4 (4个样本), Time=10 (序列长度10), Channel=64 (特征维度)。
    - [ ] **模拟 Multi-head 拆分**:
        - 假设 `n_head = 8`，计算 `head_dim` (应为 8)。
        - 使用 `view` 变换形状为 `(4, 10, 8, 8)`。
    - [ ] **转置 (Transpose)**:
        - 将形状变为 `(4, 8, 10, 8)` -> `(Batch, Head, Time, Depth)`。
        - **关键**: 理解为什么要这样做？(为了让 Head 和 Time 独立运算)。
    - [ ] **广播 (Broadcast)**:
        - 创建一个 mask 矩阵 `(10, 10)`，尝试将其加到 `(4, 8, 10, 10)` 的 tensor 上。
- **验证标准 (Acceptance Criteria)**:
    - 代码运行不报错。
    - 打印出的每个步骤 `shape` 与预期完全一致。

## 2. 手写 Self-Attention (The Heart)

**目标**: 不使用 `torch.nn.MultiheadAttention`，仅用基础算子实现 Attention。

- **实施文件**: 创建 `wk1_step2_manual_attention.py`
- **公式**: $Attention(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$
- **任务清单**:
    - [ ] **输入准备**: 定义 `(B, T, C)` 的输入 `x` (e.g., `1, 10, 64`)。
    - [ ] **Q, K, V 投影**:
        - 简单起见，可以假设 $Q=K=V=x$ (Self-Attention)，或者定义三个 `nn.Linear`。
    - [ ] **计算 Scores (QK^T)**:
        - 使用 `torch.matmul` 或 `@`。
        - **关键**: 注意 transpose 的维度。结果形状应为 `(B, T, T)` (或多头时的 `(B, H, T, T)`).
    - [ ] **Scaling**: 除以 $\sqrt{d_k}$。
    - [ ] **Softmax**: 在最后一个维度上做 softmax。
    - [ ] **Aggregation**: 乘以 $V$。
- **可视化验证**:
    - 使用 `matplotlib` 画出 `(T, T)` 的 Attention Weights 矩阵（热力图）。
    - 观察对角线是否显著（在未经训练的随机权重下不仅如此，但这是检查形状的好方法）。

## 3. 探索 Positional Encoding (位置编码)

**目标**: 理解为什么 Transformer 对顺序“色盲”。

- **实施文件**: 创建 `wk1_step3_pos_encoding.py`
- **任务清单**:
    - [ ] **验证“色盲”**:
        - 在 Step 2 的代码中，将输入 `x` 的 `Time` 维度 shuffle (打乱顺序)。
        - 观察输出结果，证明 Attention 是“集合运算”，不敏感于顺序。
    - [ ] **实现正弦位置编码 (Sinusoidal PE)**:
        - 参考 ACT 或原始 Transformer 论文公式。
        - 生成一个 `(T, C)` 的 PE 矩阵。
        - 将其加到输入 `x` 上：`x = x + pe`。
    - [ ] **可视化**: 画出 PE 矩阵的热力图，观察其规律（正弦波纹）。

## 4. 总结与回顾

- [ ] 完成上述三个脚本。
- [ ] **自我提问**:
    - 如果 Q 和 K 的特征维度不一样，能做 Attention 吗？
    - 为什么 Scores 矩阵是 `(T, T)`？它的每一行代表什么？
    - Softmax 的作用是什么？

---
**Next Step**: 完成上述代码后，根据 `task.md` 标记完成，并通知我进行 Review。
