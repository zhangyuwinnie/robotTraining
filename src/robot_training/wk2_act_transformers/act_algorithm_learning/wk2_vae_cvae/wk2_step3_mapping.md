# Step 3: 映射到 ACT (The Robotic Analogy)

**目标**: 纸上谈兵，将 CVAE 的概念对应到 ACT 的架构中。

## 核心映射 (The Mapping)

### 1. 变量对应关系

在 **MNIST CVAE** 中：
- `x`: 图片像素 (Input/Target)
- `c`: 数字标签 (Condition)

在 **ACT (Action Chunking with Transformers)** 中：

| 变量 | 对应物理意义 | 详细说明 |
| :--- | :--- | :--- |
| **`x` (Target)** | **未来 k 步的动作序列** | Action Sequence ($a_t, a_{t+t}, ..., a_{t+k}$). 这是模型想要生成的东西。 |
| **`c` (Condition)** | **当前的观察** | Current Observation. 通常包括当前的关节状态 (qpos) + 摄像头图像 (Images)。 |

---

### 2. 训练阶段 (Training)

在训练时，我们拥有 Ground Truth 数据（专家演示）：

1.  **输入**: 
    - `x` (实际发生的动作序列)
    - `c` (当时的观察)
2.  **Encoder**: 看到 `x` 和 `c`，压缩成 latent `z` (并且计算 KL loss)。
3.  **Decoder**: 拿着 `z` 和 `c`，尝试重建 `x` (计算 L1/L2 loss)。

> **直觉**: 就像教模型：“在这个观察 `c` 下，专家做了动作 `x`，你记住这个 `z` 代表的这种‘意图’或‘风格’。”

---

### 3. 推理阶段 (Inference)

在实际跑机器人时，我们**不知道**未来会发生什么（没有 `x`）：

1.  **输入**: 只有 `c` (当前的观察)。
2.  **Latent `z`**: 
    - 我们不需要 Encoder（因为没有 `x`）。
    - 我们直接取 `z = 0` (确定性推理) 或从 $\mathcal{N}(0, 1)$ 采样 (探索性/多样性)。
3.  **Decoder**: 
    - 输入: `c` + `z`。
    - 输出: 预测的 `x` (动作序列)。

---

### 4. 总结 (Summary)

> **ACT 本质上就是一个 CVAE。**

它的核心任务是学习：**“在特定情况 (c) 下，最合理的动作 (x) 分布是什么？”**

- 传统的 Policy (Deterministic): $a = \pi(s)$，输入状态直接输出一个动作。
- **CVAE Policy (Stochastic)**: $P(a|s)$，输入状态，输出动作的分布。通过 $z$ 我们可以采样出多种可能的合理解法（尽管在 ACT 推理时经常固定 $z=0$ 以求稳）。
