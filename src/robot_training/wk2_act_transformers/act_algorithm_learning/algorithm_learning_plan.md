
这是一个非常硬核且高效的“从零构建（Build from Scratch）”计划。我们将采用 **Karpathy 的 "Nano" 哲学**：不做大而全的无用功，只学 ACT 算法运行所必需的最小知识集（Minimal Viable Knowledge），然后通过写代码来验证。

### 核心原则 (First Principles)

1. **Don't memorize, derive.** (不要背诵，去推导。)
    
2. **Code > Math Notation.** (代码比数学符号更诚实。)
    
3. **Shape Analysis is King.** (时刻关注 Tensor 的维度 `(Batch, Time, Channel)`，维度对上了，逻辑通常就通了。)
    

---

### Week 1: 祛魅 Transformer (The Mechanics of Attention)

**总纲：** 这一周不看 ACT，只看 **Self-Attention**。Transformer 本质上只是一个可微分的“数据库查询”操作。我们要把 Karpathy 的 `minGPT` 拆解到最简形态。

#### Step 1: 掌握 Tensor 的物理定律 (PyTorch Gym)

- **目标：** 熟练操作 PyTorch 的维度变换。不懂 `view`, `transpose`, `broadcast`，就绝对看不懂 Transformer 代码。
    
- **Action:**
    
    - 打开 Colab/Jupyter。
        
    - 创建一个 `(Batch=4, Time=10, Channel=64)` 的随机 Tensor。
        
    - 练习把它变成 `(4, 10, 8, 8)` (模拟 Multi-head)。
        
    - 练习把它和 `(4, 10, 64)` 相乘。
        
- **Karpathy Style Check:** 如果你报错 `RuntimeError: size mismatch`，不要只修好它，要画图理解为什么维度对不上。
    

#### Step 2: 手写 Self-Attention (The "Heart")

- **目标：** 不调用 `nn.MultiheadAttention`，自己用 `matmul` 写一个 Attention。
    
- **Action:**
    
    - 实现公式：$Attention(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$
        
    - 创建三个随机矩阵 Q, K, V。
        
    - 计算 Attention Scores（权重矩阵）。
        
    - **关键理解：** 观察 Scores 矩阵，它是一个 `(Time, Time)` 的方阵。这代表了第 i 个动作和第 j 个动作的相关性。
        
- **Resource:**
    
    - **必看：** Andrej Karpathy YouTube - "Let's build GPT: from scratch, in code, v.2" (前 1 小时即可，重点看 `Head` 类的实现)。
        

#### Step 3: 理解 Positional Encoding

- **目标：** 明白为什么 Transformer 需要“位置”。
    
- **First Principle:** Self-Attention 是集合运算（Set Operation），它不知道顺序。把句子打乱，Attention 结果是一样的。而在机器人控制中，动作 1 和动作 2 的顺序至关重要。
    
- **Action:**
    
    - 直接看 ACT 源码中的 `PositionEmbeddingSine`。不需要深究数学公式，只需要知道它生成了一个和数据一样大的固定矩阵，直接**加**在数据上即可。
        

---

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
    

---

### Week 3: 拆解 ACT 架构 (The Architecture Assembly)

**总纲：** 这一周我们将前两周的积木拼成 ACT。重点是搞清楚 Data Flow（数据流向）。

#### Step 1: 理解 ACT 的 CVAE Encoder

- **目标：** 搞懂训练时的“作弊”流程。
    
- **First Principle:** 训练是为了让模型学会压缩“未来”。
    
- **Action:**
    
    - 画出数据流图： `[CLS] + Joint_History + Action_Future` --> BERT Encoder --> `z` distribution。
        
    - 理解为什么这里用 `[CLS]` token？（因为它聚合了整个序列的信息，我们只想要一个总体的风格向量，而不是每一步的风格）。
        

#### Step 2: 理解 ACT 的 Policy Decoder (DETR style)

- **目标：** 搞懂“Query”是什么。
    
- **Action:**
    
    - 这是最难理解的部分。想象你在向模型提问。
        
    - 你拿着 100 个空白的盘子（Query Embeddings），排队走到模型面前。
        
    - 模型（Transformer Decoder）看着它的记忆（Encoder output: 图像+关节特征）和你的风格（z）。
        
    - 模型往这 100 个盘子里分别放入了 100 个动作。
        
    - **关键代码阅读：** 搜索 `nn.TransformerDecoder` 的 PyTorch 文档。
        

#### Step 3: Loss Function (损失函数)

- **目标：** 机器是怎么学习的？
    
- **Action:**
    
    - **L1 Loss:** 预测动作和真实动作的距离（这就让你抓得准）。
        
    - **KL Divergence:** 预测的分布 $z$ 和 标准正态分布 $\mathcal{N}(0, 1)$ 的距离（这就防止模型“死记硬背”，强迫它学通用的规律）。
        

---

### Week 4: 代码即真理 (Code is Ground Truth)

**总纲：** 只有运行起来的代码才是真的。为了避免被原仓库 (ACT Repo) 复杂的工程细节淹没，我们将采用 **"Nano ACT"** 策略：先自己写一个最简版，再去读原码。

#### Step 1: 手写 `min_act.py` (Build Micro ACT)

- **目标：** 不看原码，仅用 PyTorch 原生组件实现 ACT 的核心 Forward Pass。
- **Action:**
    - 创建 `wk4_min_act/min_act.py`。
    - **CVAE Encoder:** `Input (Joint + Action)` -> `[CLS]` -> `BERT` -> `z` (Mean, Var)。
    - **Policy Decoder:** `Input (z + Joint + Query)` -> `TransformerDecoder` -> `Action Sequence`。
    - **验证:** 随便造点假数据 (`torch.randn`)，喂进模型，只要不报错且输出 Shape 对得上 `(Batch, Time, Action_Dim)`，就算成功。

#### Step 2: 对照阅读 `detr_vae.py` (The Real Deal)

- **目标：** 带着上帝视角去读 Tony Zhao 的源码。
- **Action:**
    - `git clone https://github.com/tonyzhaozh/act`
    - 对比你的 `min_act.py` 和 `detr_vae.py`。
    - **找不同：** 看看它多了什么？（提示：Positional Encoding 的处理、ResNet Backbone 的细节）。

#### Step 3: 理解 Inference Loop (推理循环)

- **目标：** 明白 Temporal Ensembling（时间集成）。
- **Action:**
    - 看 `imitate_episodes.py`。
    - 找到 `query_frequency` 这个参数。
    - **逻辑：** 虽然我一次预测了 100 步，但我只执行前 $k$ 步，然后我就重新拍照、重新预测。这就像开车，虽然你看得很远，但你每秒钟都在微调方向盘。
        

---

### 极简启动包 (Starter Pack)

为了防止你迷失在资料海中，我只推荐**三个**必须要看的链接：

1. **Transformer 基础:** [YouTube] Andrej Karpathy - "Let's build GPT" (只看 Self-Attention 部分)。
    
2. **PyTorch 形状操作:** PyTorch 官方文档 `torch.Tensor.view` 和 `torch.einsum`。
    
3. **ACT 源码:** Github `tonyzhaozh/act` -> `detr/models/detr_vae.py`。
    

我能为你做的下一步：

你想让我为你生成 Week 4, Step 2 提到的那个 "Debug 模式学习脚本" 吗？它可以作为一个独立的 Python 文件运行，不需要任何数据，直接打印出 ACT 模型内部每一步的 Shape 变化。这会是你理解代码的“金钥匙”。
