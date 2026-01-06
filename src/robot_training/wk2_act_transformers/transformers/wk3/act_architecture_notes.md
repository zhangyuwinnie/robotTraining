# Week 3: 拆解 ACT 架构 (The Architecture Assembly)

**总纲：** 这一周我们将前两周的积木拼成 ACT。重点是搞清楚 Data Flow（数据流向）。

---

## Step 1: 理解 ACT 的 CVAE Encoder (训练时的“作弊”流程)

**目标：** 搞懂模型是如何压缩“未来”的。

### 1.1 First Principle (第一性原理)
- **训练 vs. 推理 (Training vs. Inference):**
    - **训练 (Training):** 我们拥有机器人*未来*的动作序列。我们利用这些信息来教模型学习一种“风格”或“意图” ($z$)。
    - **推理 (Inference):** 我们*没有*未来。我们只能从先验分布（通常是 $\mathcal{N}(0, 1)$ 或基于当前状态条件）中采样 $z$，以此来猜测风格。
- **核心逻辑:** Encoder 的工作就是看 *当前状态* + *未来动作*，把它们压缩成一个潜在变量 (Latent Variable) $z$。

### 1.2 Data Flow Visualization (数据流图)

*(注：如果你无法看到下方的流程图，说明你的编辑器不支持 Mermaid 插件。请直接查看下方的文字版图解)*

**文字版数据流图 (ASCII Art):**

```text
       [输入 Inputs]
 (CLS Token, 关节历史, 未来动作)
           |
           v
    +----------------+
    |  BERT Encoder  |
    +----------------+
           |
           v (取 [CLS] 位置的输出)
           |
    [ z 分布 (均值, 方差) ]
           |
           v (采样)
           |
      [ 采样得到的 z ]
```

*(如果你想看渲染后的图表，可以将以下代码复制到 [Mermaid Live Editor](https://mermaid.live/) 查看)*

```mermaid
graph TD
    subgraph Inputs
        CLS["[CLS] Token"]
        Joint["Joint History (当前关节状态)"]
        Future["Action Future (真实未来动作)"]
    end

    subgraph "BERT Encoder"
        Encoder["Transformer Encoder"]
    end

    subgraph Output
        Z_Dist["z 分布 (均值, 方差)"]
        Z_Sample["采样得到的 z"]
    end

    CLS --> Encoder
    Joint --> Encoder
    Future --> Encoder

    Encoder -->|取 CLS 对应的输出| Z_Dist
    Z_Dist --> Z_Sample
```

### 1.3 `[CLS]` Token 的作用
- **它是什么？** 一个添加在序列最开头的特殊 Token（借用自 BERT）。
- **为什么要用它？**
    - Transformer 对*每个*输入 Token 都会输出一个向量。
    - 如果输入序列长度是 $L$，输出就是 $L \times D$。
    - 但我们只需要**一个向量**来代表整个序列的“风格”。
    - `[CLS]` token 的输出通过 Self-Attention 聚合了所有其他 Token 的全局信息。
    - 我们取 `output[0]` (即 [CLS] 位置的输出) 作为 $z$ 的来源（经过投影层）。

---

## Step 2: 理解 ACT 的 Policy Decoder (DETR style)

**目标：** 搞懂模型是通过什么机制把“风格” + “观察” 翻译成一连串动作的。

### 2.1 “Query” 的概念 (最难理解的部分)
- **类比：** 想象你在吃自助餐。
    - **Backbone (Encoder Output):** 摆满食物的自助餐台（包含图像特征 + 关节状态 + 风格 $z$）。
    - **Query Embeddings (查询向量):** 手里拿着空盘子的 100 个人，他们为你工作。
    - **Action:** 这 100 个人走向餐台。每个人都有特定的指令（在训练中学到的）：
        - 第 1 个人 (Query 0): “我要取第 $t=0$ 步的动作。”
        - 第 2 个人 (Query 1): “我要取第 $t=1$ 步的动作。”
    - **Output:** 他们带着装满食物的盘子回来（这就变成了预测的动作）。

### 2.2 机制: Cross-Attention (交叉注意力)
- **Decoder 的输入:**
    1.  **Query (Target):** 固定的、可学习的 Embedding。它们不会随输入图像变化。它们就像是“卡槽”或“提问者”。
    2.  **Key/Value (Memory):** CNN 提取的图像特征 + 关节感知 + 潜在变量 $z$。（这是 Queries “看”的内容）。
- **过程:**
    - Transformer Decoder 使用 **Cross-Attention**。
    - $Q$ = 固定 Queries。
    - $K, V$ = 图像/状态/$z$ 的 Embeddings。
    - Queries 通过 Attention 机制在图像和状态中寻找相关信息，以此算出它们应该包含什么动作。

### 2.3 `nn.TransformerDecoder`
- 在 PyTorch 中，这个模块堆叠了多层：
    1.  **Self-Attention:** Queries 之间互相交流（协调动作的整体连贯性）。
    2.  **Cross-Attention:** Queries 此时才去看 Encoder Memory（根据观察调整动作）。
    3.  **Feed Forward:** 处理信息。

---

## Step 3: Loss Function (损失函数 - 机器是怎么学的)

**目标：** 这是“老师”，告诉模型它表现得怎么样。

### 3.1 Total Loss (总损失)
$$ Loss = \lambda_{L1} \cdot L_{L1} + \lambda_{KL} \cdot L_{KL} $$

### 3.2 L1 Loss (重构损失)
- **定义:** $\text{Mean}(| \text{预测动作} - \text{真实动作} |)$
- **作用:** 强迫机器人动作精准。它比较 Decoder 输出的轨迹和真实的轨迹。
- **直觉:** “哪怕偏了 1 厘米也要罚。”

### 3.3 KL Divergence Loss (正则化损失)
- **定义:** Encoder 输出的 $z$ 分布与标准正态分布 $\mathcal{N}(0, 1)$ 之间的距离。
- **为什么要用它？**
    - **防止“作弊”:** 如果没有它，Encoder 可能会把*未来动作的精确值*藏在 $z$ 里（例如 $z = 12.55$），Decoder 直接读这个数就行了，完全不需要看图像。
    - **强迫泛化:** 强迫 $z$ 成为一个“模糊”的云（正态分布），这样相似的情况会有相似的 $z$。
    - **允许推理:** 在推理时（Inference），我们没有未来动作，也没有 Encoder。我们只能从 $\mathcal{N}(0, 1)$ 中随机采样 $z$。如果我们训练时没强迫 Encoder 输出接近 $\mathcal{N}(0, 1)$ 的东西，那我们推理时采样的 $z$ 就全是毫无意义的垃圾值。

---

**ACT 架构组装总结:**
1.  **Encoder**: 压缩 (未来动作 + 观察) $\rightarrow$ $z$。
2.  **Decoder**: 接收 ($z$ + 观察 + Query Slots) $\rightarrow$ 预测动作序列。
3.  **Loss**: L1 让动作准，KL 让 $z$ 有意义且可用。

---

## 附录：基础概念补给站

### Q1: 什么是 Data Flow (数据流)?
- **定义:** 指数据（也就是张量 Tensor）在神经网络中流动的路径。
- **类比:** 就像水流过复杂的管道系统。
    - **源头 (Inputs):** 比如图片像素、关节角度。
    - **管道 (Layers):** 每一层网络（Linear, Attention, Conv2d）都在处理并改变这个“水流”的形状和成分。
    - **终点 (Outputs):** 最终预测出的动作。
- **为什么重要?** 搞懂 Data Flow 就等于搞懂了模型在“做什么”。如果不清楚数据是怎么流的，看代码就会像看天书。通常我们用 `(Batch, Time, Dimension)` 这样的 Shape 变化来追踪它。

### Q2: `graph TD` 是什么语法?
- **Mermaid:** 这是一种在 Markdown 文档中直接“写”图表的语言。不需要用画图软件，直接写代码就能生成图。
- **解释:**
    - `graph`: 声明我要画一个流程图。
    - `TD`: 代表 **T**op-**D**own，意思是“从上往下”画。（也可以用 `LR` 代表 Left-Right 从左往右）。
    - `A --> B`: 表示创建一个从节点 A 指向节点 B 的箭头。


### Q3: 什么是 CLS Token?
- **全称:** Classification Token (分类标记)。
- **来源:** 最早由 BERT 模型引入。在 NLP 任务中，如果我们要对整个句子进行分类（例如：这句话是“正面”还是“负面”评价？），我们需要一个代表整个句子的向量。
- **机制:**
    - 它是一个人为添加的、没有任何实际含义的特殊符号，放在序列的第一个位置。
    - 经过 Transformer 的层层“注意力”混合后，这个位置的输出向量就被训练成包含了整个序列的精华信息。
- **在 ACT 中的作用:**
    - 我们的输入是 `[Joint_History, Future_Action_1, Future_Action_2, ...]`。
    - 这是一个序列，但我们想要**一个**向量 $z$ 来代表这个序列体现出的“风格”。
    - 所以我们在最前面加个 `[CLS]`。
    - 模型处理完后，我们只取 `[CLS]` 对应的那个输出向量，把它当作 $z$（风格）。其他的输出向量就被丢弃了（在 Encoder 阶段）。

### Q4: 神经网络设计哲学：什么时候升维，什么时候降维？
- **核心直觉:** 你的直觉非常准！“思考”通常需要在高维空间进行。
- **低维输入 (Dense Input, e.g., 关节角度 14维):**
    - **状态:** 信息高度压缩，特征纠缠在一起（耦合）。
    - **操作:** **升维 (Up-Projection)**。
    - **目的:** “解耦 (Disentangle)”。就像把揉成一团的纸（低维）在空中展开（高维），这样更容易画线区分不同的区域。
- **高维输入 (Sparse Input, e.g., 图像 784维/百万像素):**
    - **状态:** 信息稀疏，大量冗余（比如纯色背景）。
    - **操作:** **先提取特征 (Feature Extraction)**，这通常是一种“降维”或“整理”。
    - **目的:** 扔掉垃圾信息，留下精华特征。
- **通用范式 (The Recipe):**
    1.  **Input Projector**: 不管输入是大是小，统一映射到一个 **Hidden Dimension (工作台大小)**（例如 256, 512, 768）。
    2.  **Backbone (Thinking)**: 在这个 Hidden Dimension 里进行复杂的 Transformer/ResNet 运算。
    3.  **Head (Output)**: 最后把结果投影回任务需要的维度（例如 14维动作）。

### Q5: 为什么是 `cat(dim=1)` 而不是 `cat(dim=2)`?
- **提问:** 为什么不把 `Joint` 和 `Action` 的特征拼在一起（比如前100维是Joint，后100维是Action），却要拼在时间轴上？
- **维度物理义:**
    - `dim=1` (Time/Sequence): **“词 (Words)”**。拼在这里意味着它们是**独立的对象**。
    - `dim=2` (Channel/Feature): **“含义 (Meaning)”**。拼在这里意味着它们是**同一个对象的不同属性**。
- **原因 1: 序列长度对不上 (核心原因)**
    - `Actions` 是一个序列 (Length=10)。
    - `Joint` 只是一个状态 (Length=1)。
    - 你没法直接把“1个人”的属性拼到“10个人”身上，除非你把这1个人复制10份。
- **原因 2: Transformer 的本质 (Attention)**
    - **Cat dim=1**: 创造了 `[Token A, Token B]`。Transformer 会用 **Attention** 去计算 A 和 B 的关系。这是**动态**的。
    - **Cat dim=2**: 创造了 `[Token AB]`。Transformer 会用 **Linear (MLP)** 去混合 A 和 B 的特征。这是**静态**的。
    - 在 ACT 里，我们希望 Encoder 去“观察”动作序列和当前状态的关系，所以把它们当作独立的 Token (dim=1) 更加合理。

### Q6: TransformerEncoderLayer vs MLP Encoder (微观对比)
- **提问:** TransformerEncoder 也有 Linear+ReLU 吗？跟 MLP Encoder 有啥区别？`nhead` 是干嘛的？
- **结构拆解:**
    - **MLP Encoder (CVAE MNIST):**
        - 结构: `Input -> Linear -> ReLU -> Linear (Mu/LogVar)`。
        - 本质: **暴力压缩**。它只看当前的输入，把所有信息揉碎。
    - **TransformerEncoderLayer (ACT):**
        - 结构: `Input -> [Self-Attention] -> [LayerNorm] -> [FeedForward (Linear+ReLU+Linear)] -> [LayerNorm]`.
        - **是的！它包含 MLP！** 其中的 `FeedForward` 部分就是一个标准的 Linear+ReLU+Linear。
        - **区别:** 它多了一个 **Self-Attention** 模块。
            - MLP: 自己算自己的。
            - Attention: 算自己和其他每一个 Token 的关系。
- **nhead (多头注意力) 的作用:**
    - **类比:** 就像人有两只眼睛（甚至更多）。
    - 如果 `nhead=1`: 我只能关注一种关系（比如“动作A和动作B的时间邻近性”）。
    - 如果 `nhead=8`: 我可以同时关注 8 种不同的关系（Head 1 关注时间，Head 2 关注关节协调，Head 3 关注幅度...）。
    - **结论**: `nhead` 让模型具有了“多视角思考”的能力。

