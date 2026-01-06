# Transformer 学习笔记 (Week 1)

## 1. 核心维度概念 (The "Universal API")
Transformer 处理所有数据的标准维度是 **(B, T, C)**：
- **B (Batch)**: 批次大小。即“平行宇宙”的数量，互不干扰。
- **T (Time/Sequence)**: 序列长度。LLM 里是 Token 数，机器人里是时间步。
    - *关键点*: Transformer 的本质是处理这个维度上的**全连接关系**。
- **C (Channel/Dimension)**: 特征维度。描述一个时间点上的具体信息量 (Embedding Size)。

## 2. 深度问答记录 (Deep Dive Q&A)

### Q1: 为什么是 (B, T, C)？
- **原因**: 这是最通用的格式。
    - **LLM**: 处理文本序列 (Time = 单词顺序)。
    - **Robotics**: 处理动作/状态序列 (Time = 物理时间)。
    - **Image/Video**: 虽然它们原声是 4D (H, W) 或 5D (T, H, W)，但都会通过 Patching 技术被“拍扁” (Flatten) 成 1D 的 Token 序列，强行塞进 (B, T, C) 格式。这是为了复用 Transformer 强大的架构。

### Q2: 为什么 `torch.matmul` 只算最后两个维度？
- **误区**: 以为 `(1, 10, 64) @ (64, 64)` 是用 `(10, 64)` 这个大块去乘。
- **真相**: 
    - 数学上：矩阵乘法定义在 2D。
    - 工程上：PyTorch 遵循“最后两维是矩阵，前面都是 Batch”的约定。
    - 实际上：GPU 会把前面所有维度（Batch, Time）flatten 成一个大矩阵来一次性加速运算，物理上确实是一起算的，但逻辑上是分开的。

### Q3: 为什么要 Multi-Head Split？
- **核心**: 一心多用。
- 将大的 Channel (64) 切分成多个 Head (8 x 8)。
- 让每个 Head 独立学习一种特定的关系（比如 Head 1 学语法，Head 2 学指代）。

### Q4: 为什么要 Transpose (`transpose(1, 2)`)？
- **误区**: `view` 之后就已经分好了吗？
- **真相**: `view` 只是逻辑切分，内存里 Head 数据是交错的 (`H1, H2, H3, H1...`)。
- `transpose` 将维度变为 `(B, Head, Time, Dim)`。
- 通过 `.contiguous()`，我们从物理上把属于 **同一个 Head** 的所有时间步数据聚在一起。
- **目的**: 让 GPU 能并行处理 8 个独立的“小脑”，而不是跳跃式读取内存。

### Q5: `nn.Linear` 到底在做什么？
- 公式：$y = xW^T + b$。
- **几何意义**: **高维旋转**。
- **Attention 中的作用**:
    - **Query (Q)**: 把词向量旋转到“我在找什么”的方向（例如：蓝色 -> 找名词）。
    - **Key (K)**: 把词向量旋转到“我是什么”的方向（例如：天空 -> 我是名词）。
    - **Dot Product**: 旋转后，方向一致就会产生高分（匹配）。

### Q6: Mask (掩码) 的作用？
- **定义**: 一个 `(Time, Time)` 的规则矩阵。
- **用途**:
    1. **Padding Mask**: 忽略补零的 `<PAD>`。
    2. **Causal Mask**: 生成式模型中，防止偷看未来。
- **Broadcasting**: 我们只需要定义一个 `(10, 10)` 的 Mask，PyTorch 会自动广播到 `(Batch, Head, 10, 10)`，让所有头遵守同一套规则。

## 3. 纠正的重要误区
- **Token != Word**: LLM 里的 T (Time) 是 Token 数量，不是单词数量。"The cat" 可能是 2 个 Token，复杂词可能被拆分。
- **Context Window != Input Size**: Context Window 是最大 T 长度。
- **View vs Memory**: `view` 不改变内存，只是改变“看法”。要想让数据物理移动（变紧凑），需要 `transpose` 后配合 `.contiguous()` 或发生实际运算。

### Q7: 为什么要除以 $\sqrt{d_k}$ (Scaling)？
- **现象**: 如果 `d_k` (特征维度) 很大，点积结果的数值范围依然会很大（例如 -20 到 +20）。
- **问题**: 数值过大导致 **Softmax 进入饱和区**（梯度为 0），模型学不动。
- **为什么是 $\sqrt{d_k}$ 而不是 $d_k$**:
    - 统计学规律：两个标准正态分布变量相乘求和后，方差会变为 $d_k$。
    - 除以标准差 $\sqrt{d_k}$ 可以让输出的方差回归到 **1**（标准正态分布）。
    - *类比*: 就像把音量调回到“听得清且不刺耳”的正常分贝。

### Q8: Softmax 到底在做什么？
- **功能**: **归一化 (Normalization)**。
- **Attention Budget**: 假设这一刻只有 100% 的注意力精力，Softmax 负责把它分配给不同的 Token。
- **Dim=-1**: 在“Key”的维度上操作。即“对于当前的 Query，我在所有 Candidate Keys 里怎么分配这 100%”。

### Q9: 最后的 Output 即 Aggregation 是什么？
- **操作**: `Attention Weights` (概率) @ `V` (信息)。
- **本质**: **加权信息融合 (Weighted Sum)**。
- **意义**:
    - 这不是简单的“挑选”，而是“混合”。
    - 例子："Bank" (Query) 可能会抓取 80% 的 "River" (Value) 和 20% 的 "Water" (Value) 信息融合进自己。
    - 结果：更新后的 "Bank" 向量不再只是单词本身，而是包含了上下文信息的“河岸”。


### Q10: Unembedding (Last Linear Layer) 到底在做什么？
- **高阶直觉**: 它本质上就是 **RAG (Retrieval) 里的 Vector Search**。
- **Mapping**:
    - **Query**: 你的 **Context Vector** (模型生成的“意思”)。
    - **Database**: 你的 **LM Head Weights Matrix** (存有 50,000 个单词 Prototype 的“字典”)。
    - **Metric**: **Dot Product** (计算相似度)。
- **过程**: 模型拿着手里的“意思”(Query)，去和字典里的 50,000 个词 (Keys) 逐一比对，看跟谁最像。
- **区别**:
    - **Vector DB**: 外部存储，可以随时增删知识。
    - **LM Head**: 内部记忆 (Weights)，是“写死在脑子里的字典”。


### Q11: Feed Forward Network (FFN/MLP) 是什么？为什么要它？
- **结构**: 通常是 `Linear(C -> 4C) -> Activation(ReLU/GELU) -> Linear(4C -> C)`。
- **直觉理解**:
    - **Attention** = **"Gathering" (收集)**。像是开会，大家交换信息。
        - *Input*: 我知道的。 *Output*: 我结合了大家意见后知道的。
        - *局限*: 它只是线性组合（加权平均），没有产生新知识/深度推理。
    - **FFN** = **"Thinking" (消化/推理)**。像是会后每个人回到工位自己思考。
        - 它是 **Position-wise** 的，独立处理每一个 Token，互不干扰。
        - 它可以从收集到的上下文里推理出更复杂的特征。
- **Key-Value Memory 假说**:
    - 有研究认为 FFN 层实际上存储了大量的**事实性知识**（如 "法国首都" -> "巴黎"）。
    - 第一层 Linear 负责识别 patterns (Key)，第二层 Linear 负责输出对应的 value。
- **维度膨胀 (4x)**:
    - 既然要推理，就需要更大的“草稿纸”。也就是把 64 维特征投射到 256 维，拆解得更细致处理完再压缩回去。


### Q12: FFN Expansion (C -> 4C) vs Unembedding (C -> Vocab) 是一回事吗？
- **数学上**: 是的！**完全一样**。它们都是 **Up-projection (升维)**，都是 `Input @ W.T`。
- **目的上**: 有本质区别。
    - **FFN Expansion**: 是为了 **"Disentanglement" (解纠缠)**。
        - 就像把一张揉皱的纸（低维）在更高维空间展开，这样才能把复杂的图案（特征）用简单的刀（ReLU）切开。
        - 它是**过程态**，展开处理完还要压缩回去 (`4C -> C`)。
    - **Unembedding**: 是为了 **"Classification" (分类)**。
        - 每一维代表一个具体的单词类别。
        - 它是**终态**，一旦展开就不再回去了，直接算概率。
- **直觉类比**:
    - **FFN**: 把复杂的积木倒在更大的地板上（升维），拼好后再装回小盒子里（降维）。
    - **Unembedding**: 把拼好的积木对应到说明书上的 50,000 种完成图里（升维匹配）。


### Q13: Attention 和 FFN 都是 NN，本质区别究竟在哪？
- **误区**: "都是矩阵乘法，所以是一样的。"
- **本质区别 1: 数据流向 (Routing/Connectivity)**
    - **FFN**: 是 **Strictly Position-wise** (严格独立)。
        - 公式: $y_t = FFN(x_t)$。
        - 就像每个人都在封闭的房间里考试，绝对不允许看别人的试卷。它**物理上**无法访问 $x_{t-1}$。
    - **Attention**: 是 **Mixing** (混合)。
        - 公式: $y_t = \sum (Weights \times x_i)$。
        - 它的唯一目的就是“抄袭”别人的信息。它打破了房间的墙。
- **本质区别 2: 权重的性质 (Static vs Dynamic)**
    - **FFN**: **静态权重 (Static Weights)**。
        - $W1, W2$ 是训练完就固定的。不管输入是 "Cat" 还是 "Dog"，它都用同一套矩阵去乘。
        - 它的逻辑是死板的：“见到 A 就转成 B”。
    - **Attention**: **动态权重 (Dynamic Weights / Data-dependent)**。
        - 它的核心“权重”不是 $W_q, W_k$，而是 **Attention Scores** (那个 $T \times T$ 的热力图)。
        - 这个热力图是**根据输入实时计算出来的**。
        - *例子*: 处理 "Apple" 时，它可能关注 "Red"；处理 "Apple Inc" 时，它会瞬间改变关注点去关注 "Tech"。这种**“根据输入改变连接强度”**的能力，是 Attention 的灵魂。


### Q14: Self-Attention 里的 "Self" 到底是什么意思？
- **核心洞察**: 传统 NN 是 **Input × Weights**；而 Attention 是 **Input × Input**。
- **传统 NN (FFN)**:
    - 数据只和**权重**（外部知识）发生运算。
    - 权重是训练好固定的，是"死的"。
- **Self-Attention**:
    - 输入 $x$ 被投影成三个"分身" (Q, K, V)。
    - **分身之间互相运算 (Self-interaction)**：`Q @ K.T`。
    - 这产生了**数据依赖的动态权重 (Data-dependent weights)**。
    - 这是 Transformer 能理解"上下文"的根本原因。
- **直觉比喻**: 传统 NN 是拿着答案卡（Weights）去做选择题；而 Attention 是让同学们（Tokens）互相讨论，然后根据讨论结果（Scores）去做综合判断。

## 4. 补充细节 (Implementation & Complexity)

### 🧠 新学到的核心概念 (Key Concepts)

*   **Implementation Efficiency (实现技巧)**:
    *   **理论**: 好像应该有 num_heads 个独立的 `(C, d_k)` 小矩阵。
    *   **实际**: 代码实现是一个巨大的 `(C, C)` 矩阵一次算完，然后用 `view` 拆分。
    *   **优点**: 大矩阵乘法 (Big Matrix Multiplication) 在 GPU 上比很多小矩阵并行更高效。

*   **Complexity Trade-off (复杂度假象)**:
    *   **计算量 (FLOPs)**: **不变**。`[B, T, C] @ [B, C, T]` (单头) vs `8 * [B, T, d_k] @ [B, d_k, T]` (多头)。因为 `C = 8 * d_k`，总乘法次数完全一样。
    *   **内存 (Memory)**: **变大 (8倍)**。Attention Score 矩阵从 `(B, T, T)` 变为 `(B, Head, T, T)`。这是 Long Context 的主要瓶颈 ($O(T^2)$)。

*   **Heatmap Visualization**:
    *   **读图法则**: **行 (Row) 找 列 (Col)**。
    *   Row = **Query** (当前 Token, "Target")。
    *   Col = **Key** (被关注 Token, "Source")。
    *   *例子*: (Row 0, Col 1) 高亮 -> "Token 0 正在强烈关注 Token 1"。

### 🚫 纠正的误区 (Misconception Fixes)
*   **误区**: "拆分成 8 个 Head 后，维度变成 `[B, 8, T, T]`，计算量是不是变大了？"
*   **修正**: 计算量没变，因为内部维度 `d_k` 变小了 (`512 -> 64`)。我们是用“把特征切细”换取了“多路并行关注”的能力。但**显存占用**确实显著增加了 (保存了 8 份不同的 Attention Pattern)。

*   **误区**: "Scaling 为什么要除以 $\sqrt{d_k}$ 而不是 $d_k$？"
*   **修正数学直觉**: 方差的缩放性质是 $Var(X/c) = \frac{Var(X)}{c^2}$。
    *   原始方差是 $d_k$。
    *   如果我们除以 $d_k$，方差变为 $d_k / d_k^2 = 1/d_k$ (变得太小，过度平滑)。
    *   只有除以 $\sqrt{d_k}$，方差才变为 $d_k / (\sqrt{d_k})^2 = 1$ (保持标准正态分布)。

### Q15: Positional Encoding (PE) 的公式究竟在干什么？为什么是 10000？
- **公式**:
    - `PE(pos, 2i)   = sin(pos / 10000^(2i/d))`
    - `PE(pos, 2i+1) = cos(pos / 10000^(2i/d))`
- **What**: 
    - 为每个位置 `pos` 生成一个独一无二的向量身份证。
    - 想象一个有很多根指针的机械钟：
        - `i=0` (低维): 像**秒针**，频率极高 (分母为 1)，转得飞快。
        - `i=max` (高维): 像**时针**，频率极低 (分母为 10000)，转得极慢。
    - 每一时刻 `pos`，所有指针的指向组合都是唯一的。
- **Why (核心天才点)**: 
    - **相对位置线性关系 (Theory of Offset)**: 
        - sin(α + β) 可以展开为 sinα·cosβ + ...
        - 这意味着：`PE(pos + k)` 可以由 `PE(pos)` 乘以一个固定的**旋转矩阵**得到。
        - **结果**: 模型只需要学一个简单的线性变换，就能理解“往后看 k 个词”这种操作，而不需要死记硬背每个绝对位置。
    - **外推性 (Extrapolatable)**:
        - 因为是连续函数，即使推理时遇到比训练时更长的序列 (pos > max_len)，公式依然能算出一个合理的向量，符合同样的数学规律。
- **10000 是固定的吗？**:
    - **是人为选定的 (Heuristic)**。
    - 它决定了“最慢那一根时针”的波长（周期）。
    - 选 10000 是为了保证在常用的几千长度序列内，波形不会循环重复。如果处理 100k+ 的超长上下文 (Long Context)，通常需要把这个基数 (Base) 调得非常大 (如 RoPE base=500,000)。

### Q16: PE 公式里的 10000^(2i/d) 和 ω 到底是什么物理意义？
- **公式拆解**: `sin(pos / 10000^...)` 可以看作 `sin(pos · ω)`。
- **ω (角速度)**: 决定了旋转的快慢。
    - 低维 (i=0): `ω=1`，转得飞快 (秒针)。
    - 高维 (i=max): `ω=1/10000`，转得极慢 (时针)。
- **10000^... (波长/周期)**: 决定了转一圈需要多少步。
- **结论**: 左边的维度负责记录微小的位置变化，右边的维度负责记录宏观的波段。

### Q17: 把 PE 直接加到 x 上，信息不会混淆吗？模型怎么区分？
- **直觉疑问**: "Word + Pos" 就像把红颜料倒进蓝颜料，还能分清谁是红谁是蓝吗？
- **答案**: 能。因为它们在**高维空间**里是**近似正交 (Nearly Orthogonal)** 的。
    - *类比*: 就像给黑白照片(Word)蒙上一层淡红色的滤镜(Pos)。
    - 你既能看清照片内容是“猫”(语义)，也能看出照片色调是“红色”(位置)。
- **数学原理 (Soft Separation)**:
    - Attention 计算公式展开后会自动分裂成四项：
        - `Score = (W + P) · (W + P).T`
        - `Score = W·W.T + W·P.T + P·W.T + P·P.T`
    - **W·W**: 纯语义匹配 (Apples 找 Red)。
    - **P·P**: 纯位置匹配 (邻居找邻居)。
    - **W·P**: 混合匹配 (动词找句首的主语)。
- **结论**:
    - 模型通过训练会自动调整权重，决定此刻它想要关注“语义”还是“位置”。
    - 这种“混合叠加”不仅节省了维度，还让模型能自由地融合两种信息源。

### Q18: 模型参数量 (e.g. Llama-2-7B) 到底是指什么？是 QKV 吗？
- **定义**: 指模型中所有 **可学习权重 (Learnable Weights)** 的浮点数总和。
- **误区**: 以为大部分参数都在 Attention (QKV) 里。
- **真相 (账单拆解)**:
    1.  **FFN (Feed Forward Network)**: **参数大户 (约占 2/3)**。
        - 每一层 FFN 都要做 `dim -> 4*dim -> dim` 的变换，包含巨大的矩阵运算。
        - 按照矩阵大小折算，相当于贡献了 **8** 个 `d × d` 的方阵。
    2.  **Attention (QKV)**: **约占 1/3**。
        - 每一层包含 `W_q, W_k, W_v, W_o` 四个矩阵。
        - 相当于贡献了 **4** 个 `d × d` 的方阵。
    3.  **Embeddings**: 词表大小 `V` 乘以维度 `d`，也是不小的开销 (如 1.3亿)。
- **估算公式**:
    - $Total Params \approx 12 \times Layers \times d_{model}^2$
    - 系数 `12` 的来源：Attention (4) + FFN (8)。

这是一个非常棒的复盘时刻！通过层层递进的提问，我们不仅完成了对论文核心章节（II, III, IV）的翻译，更重要的是，我们通过**第一性原理**的深度对话，彻底拆解了 ACT 算法最晦涩的数学原理。

以下是对我们这段深度对话的总结，梳理了你学到的核心知识体系以及我们共同攻克的认知难点：

### Q19: 有 `nn.Linear` 就算 MLP 吗？到底通过什么定义 MLP？
- **误区**: "只要有 Linear 层就是 MLP。"
- **真相**: **Strictly No**。
    - 单个 `nn.Linear`: 叫 **Linear Projection (线性投影)**。它只是空间的拉伸或旋转。
    - **MLP (Multi-Layer Perceptron)**: 必须是 **"夹心饼干"** 结构。
        - 公式: `Linear -> Activation (ReLU/GELU) -> Linear`。
- **为什么要区分？**:
    - **Projection**: 是线性的 ($W_2(W_1 x) = W_{new} x$)。如果你堆叠 100 层 Linear 但没用激活函数，它等价于只用 1 层 Linear。它没有变聪明。
    - **MLP**: 引入了 **非线性 (Non-linearity)**。这才是神经网络能够拟合任意复杂函数 (Function Approximation) 的根本原因。
- **语境下的 MLP**:
    - 在 Vision/Robotics 里，如果不特指，MLP 通常隐含着 "Global Mixing" (把所有像素/状态揉在一起) 的意味。
    - 而 Transformer 里的 FFN，虽然结构是 MLP，但为了强调它是独立处理每个 Token 的，我们更常叫它 **Position-wise FFN**。

### Q20: Projections (Wq, Wk, Wv) 到底是什么？为什么不算 MLP？
- **定义**: 它们是 **Linear Projections (线性投影)**。
    - 在 Self-Attention 里，输入 $x$ 会分别经过三个不同的 Linear 层得到 $Q, K, V$。
- **为什么不算 MLP**:
    - 它们只是单纯的矩阵乘法 $xW^T$，没有激活函数 (Non-linearity)。
    - 它们没有“思考”能力，只有“转换”能力。
- **直觉理解**:
    - 如果 MLP 是“消化与推理”的过程...
    - 那么 Projections 就是“戴眼镜”的过程。
        - **Wq**: 戴上“寻找者”眼镜 (Looking for Patterns)。
        - **Wk**: 戴上“被寻找者”眼镜 (Being Indexed)。
        - **Wv**: 戴上“信息搬运”眼镜 (Content Carrier)。
    - 数据本身没变（还是那个 $x$），只是观察的角度变了。

### Q21: nhead (多头) 是发生在 Self-Attention 还是 MLP 里？
- **答案**: **只发生在 Self-Attention 里**。
- **对比**:
    - **Self-Attention (Multi-Head)**:
        - 把 Channel 维度“切碎” (Split)。
        - 例如: 256维 -> 8个 32维。
        - **目的**: 平行宇宙。让每个 Head 去专心看一种关系（Head 0 看语法，Head 1 看上下文...）。
    - **MLP (Single-Head / Whole)**:
        - 它是“整体”运作的。
        - 它不仅不切碎，反而还通常把维度“撑大” (4x Expansion, 如 256 -> 1024 -> 256)。
        - **目的**: 综合推理。把 Attention 收集到的碎片信息，统筹到一个大熔炉里进行深加工。
- **特例**: MoE (Mixture of Experts) 架构某种程度上可以看作是 MLP 的“多头版”，但在标准 Transformer (如 ACT/Sora) 里，MLP 是不分头的。

### Q22: Attention Weights 的维度是 $T \times T$ 吗？
- **答案**: **是的** (对于单个 Head 而言)。
- **完整维度**:
    - 标准形式: `(Batch, Head, Time_Query, Time_Key)`。
    - 自注意力 (Self-Attention): `Time_Query = Time_Key = T`。所以后两维是 `(T, T)`。
- **物理含义 (谁看谁？)**:
    - **行 (Row, i)**: 代表第 $i$ 个 Token (Query)。“我是谁”。
    - **列 (Col, j)**: 代表第 $j$ 个 Token (Key)。“我在看谁”。
    - **值 matrix[i][j]**: 代表 Token $i$ 对 Token $j$ 的关注程度 (权重)。
- **操作**:
    - `Output = Weights(T, T) @ Values(T, d)`
    - 结果形状: `(T, d)`。
    - 每一行都是 $V$ 的加权平均，权重就来自 `Weights` 的对应行。

### Q23: 为什么 Merge Heads 之后还要过一层 Linear (Wo)?
- **操作**: `W_o = nn.Linear(C, C)`
- **状态**: 
    - 在 Merge 之后，`[Head 1, Head 2]` 虽然物理上拼在一起了，但**逻辑上还是分家的**。
    - Head 1 的信息只占前半段，Head 2 的信息只占后半段。信息没有流通。
- **目的**: **混合 (Mix)**。
    - Wo 的作用是让 Head 1 和 Head 2 的信息互相交流。
    - 比如：`Out_Dim_0 = 0.5 * Head1_Dim_0 + 0.5 * Head2_Dim_0`。
    - 如果没有这一层，不同 Head 的洞察永远是割裂的。

### Q24: transformer 的工作流程是怎样的？
这就是 GPT (Decoder-only Transformer) 的标准工作流。

你的每一步都说到了点子上：

1.  Self-Attention: 收集信息 (Gathering)。通过让 Token 之间互相“关注”，每一个 Token 都吸收了上下文的信息（比如 "Bank" 吸收了 "River" 的信息）。
2. FFN (Feed-Forward): 升维思考 (Thinking)。把吸收来的信息在独立空间里进行非线性加工（推理）。
3. 降维成 C: 把思考结果压缩回标准维度，方便传给下一层。
(注意：以上这三步会在 N 个 Block 层里重复很多次)
4. 最后一步: 取出最后一个 Token 的向量（因为它看过了所有前面的词，集大成者）。
5. Unembedding: 将其投射到 Vocab_Size 的空间，用 Softmax 算出概率最大的那个词。

### Q25: Multi-Head (宽) 和 Layers (深) 都在“负责不同理解”，有什么本质区别？
这是一个关于 **"并行 (Parallel)" vs "串行 (Serial)"** 的深刻问题。

- **1. Multi-Head (Width / Breadth)**
    - **方向**: **横向切分**。
    - **模式**: **分工合作 (Teamwork)**。
    - **隐喻**: 就像一个**专家委员会**坐在圆桌周围。
        - 专家A (Head 0): "我只负责看语法。"
        - 专家B (Head 1): "我只负责看时间关系。"
        - 专家C (Head 2): "我只负责看指代关系。"
    - **特点**: 他们是**同时工作**的。他们看到的 Input 是**完全一样**的（都是上一层的输出）。他们之间**不能**互相依赖。专家A不能说“我等专家B分析完了我再分析”。

- **2. Layers (Depth)**
    - **方向**: **纵向堆叠**。
    - **模式**: **递进推理 (Reasoning Steps)**。
    - **隐喻**: 就像**生产流水线**。
        - 工序1 (Layer 0): "我把生肉切块。" (浅层特征)
        - 工序2 (Layer 1): "我把肉块腌制。" (中层特征)
        - 工序3 (Layer 2): "我把肉炒熟。" (深层语义)
    - **特点**: 他们是**先后工作**的。Layer 1 没做完，Layer 2 根本没法开始。Layer 2 的输入依赖于 Layer 1 的输出。

- **总结**:
    - **Multi-Head**: 让你眼神更好，能同时注意到不同的细节。
    - **Layers**: 让你脑子更深，能进行多步的逻辑推演。