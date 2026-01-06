### Week 2: 驾驭不确定性 (The VAE Intuition)

**总纲：** 机器人世界充满了随机性（同样的抓取动作每次可能有微小不同）。这一周我们要从 deterministic（确定性）模型跨越到 stochastic（随机性）模型。我们要搞懂 ACT 的核心引擎——**CVAE**。

#### Step 1: 从 Autoencoder 到 VAE (Latent Space)

*   **实施文件**: 建立目录 `wk2` 并创建 `wk2/wk2_step1_vae_mnist.py`
*   **目标**: 理解“Latent Space”（潜变量空间）不仅是压缩，还要连续。
*   **核心任务**:
    *   [ ] **数据**: 加载 MNIST (使用 `torchvision`)。
    *   [ ] **模型**: 搭建简单 MLP 版本的 Encoder (`x -> mu, logvar`) 和 Decoder (`z -> x_recon`)。
    *   [ ] **关键技巧 (Reparameterization Trick)**:
        *   代码实现 `z = mu + exp(0.5 * logvar) * eps`。
        *   **思考**: 为什么要加 `eps` (噪音)？(迫使 Decoder 不仅仅死记坐标，而是学习区域)。
    *   [ ] **Loss**: `Reconstruction Loss` (MSE 或 BCE) + `KL Divergence` (让 z 分布接近标准正态分布)。
    *   [ ] **验证**: 训练后，随机采样一个 $z \sim \mathcal{N}(0, 1)$，喂给 Decoder，看能否生成模糊的数字图片。

#### Step 2: 升级为 CVAE (Conditional VAE)

*   **实施文件**: 创建 `wk2/wk2_step2_cvae_mnist.py`
*   **目标**: 给 VAE 加个“条件”。能够控制生成的数字（e.g., "给我画一个 7"）。这是 ACT 能够根据“当前观察”生成“动作”的关键原理。
*   **核心任务**:
    *   [ ] **Condition 定义**: 定义条件 `c` (例如数字 label 的 one-hot 编码)。
    *   [ ] **Encoder 修改**: 输入由 `x` 变为 `concat([x, c])`。
    *   [ ] **Decoder 修改**: 输入由 `z` 变为 `concat([z, c])`。
    *   [ ] **验证**: 固定 `z` (例如全0)，改变条件 `c` (从0到9)，观察输出图片的变化。这模拟了“在不同环境(c)下，机器人应该做什么动作(x)”。

#### Step 3: 映射到 ACT (The Robotic Analogy)

*   **实施文件**: 创建 `wk2/wk2_step3_mapping.md` (笔记)
*   **目标**: 纸上谈兵，将 CVAE 的概念对应到 ACT 的架构中。
*   **思考任务**:
    *   在 MNIST CVAE 中：`x`=图片像素, `c`=数字标签。
    *   在 ACT **训练**中 (Training):
        *   `x` (Target) 是什么？ -> **未来 k 步的动作序列 (Action Sequence)**。
        *   `c` (Condition) 是什么？ -> **当前的观察 (Current Joint + Images)**。
    *   在 ACT **推理**中 (Inference):
        *   我们没有 `x`。
        *   我们将 `z` 设置为 0 (无需随机) 或从 $\mathcal{N}(0, 1)$ 采样。
        *   输入 `c` (当前观察) + `z` -> Decoder -> 生成 `x` (预测动作)。
    *   **总结**: ACT 本质上就是一个 CVAE，“特定情况(c)下，最合理的动作(x)分布是什么”。
