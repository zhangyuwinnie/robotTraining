# DETR_VAE & ResNet Deep Dive

## 1. Backbone: The "Eyes" (视觉编码器)
**Backbone** (如 `ResNet18`) 负责将高维的原始像素 (Input)转换为高语义的特征图 (Feature Map)。

*   **变换过程**:
    *   **Input**: `[3, 224, 224]` (Channel=3, RGB)。像素多，无语义。
    *   **Output**: `[512, 7, 7]` (Channel=512)。像素少，语义强。
*   **"空间换语义"**: 
    *   随着层数加深，空间尺寸 ($H \times W$) 不断缩小（通过 Stride=2）。
    *   特征通道 ($C$) 不断翻倍（通过 Conv Filters）。这意味着我们将对位置的精确感知，转化为了对物体类别的深刻理解。

## 2. CNN vs ResNet vs MLP
*   **MLP (全连接)**: 暴力计算，参数爆炸，不适合图像。
*   **CNN (卷积网络)**: 
    *   **Local (局部性)**: 每次只看一小块 (eg. 3x3)。
    *   **Shared Weights (权值共享)**: 用同一个卷积核扫遍全图（不管猫在左边还是右边，用的侦测器是一样的）。
*   **ResNet (残差网络)**: 
    *   CNN 的进化版。
    *   核心是 **Residual Connection (`x + F(x)`)**，即“抄作业 + 修改”，防止深层网络梯度消失，使得训练极深的网络成为可能。

## 3. 卷积层的四大金刚
一个标准的 ResNet Block 包含四个角色：

1.  **Conv2d (观察者)**: 
    *   `nn.Conv2d(in, out, kernel, stride, padding)`
    *   **Stide=2**: 是降维的主力（长宽除以2）。
    *   **Padding**: 补边，防止边缘信息丢失，保证尺寸对齐。
    *   **Weight**: 是学习出来的核心参数，类似“面试官的评分标准”。
2.  **BatchNorm2d (政委)**: 
    *   归一化数据，防止梯度爆炸/消失，确保各层起跑线一致。
3.  **ReLU (审查官)**: 
    *   **非线性激活**。把负数砍成0。这是网络拥有“智商”（非线性拟合能力）的关键。
4.  **MaxPool2d (选拔者)**: 
    *   **无参数**。只选局部最大值。
    *   作用：降维 + 平移不变性（位置稍微挪一点，最大值还是那个）。

## 4. ACT 架构核心细节 (`detr_vae.py`)

### A. 双 Encoder 架构
ACT 有两个独立的 Transformer 组件，职责完全不同：
1.  **`encoder` (CVAE Encoder)**:
    *   **Input**: 未来的动作序列 (`actions`) + `qpos`。
    *   **Output**: Latent `z` (风格变量)。
    *   **Role**: **只在 Training 时工作**。负责“作弊”偷看答案，压缩成 `z`。
2.  **`transformer` (Policy Decoder)**:
    *   **Input**: Image Features (from Backbone) + `qpos` + Latent `z`。
    *   **Output**: 预测动作 (`pred_actions`)。
    *   **Role**: **Training/Inference 都工作**。这是真正的大脑。

### B. 输入数据的融合
*   **Vision**: `Image` -> Backbone -> `src`
*   **Proprioception**: `qpos` -> Linear Projection -> `proprio_input`
*   ACT 将两者融合，实现了 **Visuomotor Control**（手眼协调）。
*   注：`min_act.py` 因为没有 Vision，所以只用了 `qpos`，是一个“盲打”模型。

### C. 为什么 Backbone 返回两个值？
`self.backbones[0]` (Joiner) 返回：
1.  **Features**: `[Batch, 512, H, W]` (特征图)
2.  **Pos**: `[Batch, 512, H, W]` (位置编码，相送的)
这是为 Transformer 准备的，因为 Transformer 不懂位置，必须显式告诉它。
