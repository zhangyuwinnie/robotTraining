# Robot Learning Notes

## WK1: Behavior Cloning & Gymnasium

### 1. Behavior Cloning (BC) - The "Hello World" of Robot Learning
*   **Definition**: Supervised Learning for Robots. "Monkey see, monkey do."
    *   **Input**: State/Observation (What I see).
    *   **Output**: Action (What I do).
    *   **Ground Truth**: Expert Demonstration (Teacher's correct answer).
    *   **Loss Function**: MSE (Mean Squared Error). Minimize the distance between my action and the teacher's action.
*   **Core Philosophy**: Robot Learning is just **State-to-Action Regression**.
*   **The Problem (Covariate Shift)**: The main weakness of BC.
    *   **Training**: Expert only drives in the middle of the road.
    *   **Testing**: If the robot drifts to the edge (a state never seen before), it panics and crashes. Errors accumulate over time.

### 2. Tools & Libraries
*   **Gymnasium**: The **Interface** (Playground).
    *   Standardizes interactions (`reset`, `step`, `obs`, `reward`).
    *   Wraps backend physics engines (MuJoCo, Box2D, or simple math).
*   **MuJoCo**: The **Engine** (Physics Kernel).
    *   Calculates $F=ma$, collisions, and constraints.
    *   Gymnasium is the "steering wheel", MuJoCo is the "V8 engine".
*   **NumPy**: The **Data Processor**.
    *   **`.npy`**: Efficient binary serialization for N-dimensional arrays. Fast, compact, lossless.
    *   **`np.save`**: Dumps memory directly to disk (Binary Stream), unlike JSON/CSV (Text Stream).

### 3. Environment: Pendulum-v1
*   **Goal**: Swing up and balance the pole.
*   **Reward Function**: $r = -(θ^2 + 0.1 \times \dot{θ}^2 + 0.001 \times action^2)$
    *   **Penalty-based**: All terms are negative. The best possible score is 0.
    *   **Components**:
        1.  **Angle ($\theta$)**: Be upright.
        2.  **Velocity ($\dot{\theta}$)**: Be still (don't spin).
        3.  **Effort ($action$)**: Be energy-efficient (don't push hard).
    *   **Local Optima**: Sometimes "lying flat" (doing nothing) gets a better score than "trying hard but failing". Good reward design (or $\gamma$ discount) fixes this.
*   **Action Space**: Continuous Torque $[-2.0, 2.0]$.
    *   **Scalar**: A single number representing both magnitude and direction (sign).
    *   **Pivot Point**: Force is applied at the axis of rotation.

## 4. Physics Concepts
*   **θ_dot ($\dot{\theta}$)**: Angular Velocity.
    *   $\dot{\theta} = d\theta / dt$.
    *   Crucial for control because it allows **prediction**. Knowing "how fast it's falling" lets you react *before* it falls.
*   **Action as Torque**:
    *   $Torque = Force \times Moment Arm$.
    *   We control the motor at the joint, so the effective force depends on mechanics. We simplify this to just "Torque".

### 5. Architectural Patterns
*   **Teacher-Student Model**:
    *   **Teacher**: Hard-coded math formula (Energy Control + PD Control).
    *   **Student**: Neural Network (MLP).
    *   **Process**: Teacher is "distilled" into the student via data.
*   **Black Box Thinking**:
    *   As an AI engineer, treat the Expert Policy as a black box. You don't need to derive the physics; you just need to clone the I/O behavior.

### 6. Deep Learning Fundamentals (Neural Networks)
*   **MLP (Multi-Layer Perceptron)**:
    *   **类比**: 一个“决策委员会”或“学徒”。
    *   **结构**: Input Layer -> Hidden Layers (思考者) -> Output Layer (总结者)。
    *   **"Universal Approximation"**: 理论上 1 个 hidden layer 足够拟合任何函数（曲线），但 2+ layers 效率更高（分层学习）。
*   **Linear Layer (`nn.Linear`)**:
    *   **机制**: **z = x · Wᵀ + b**。
    *   **内部**: 包含 **W** (Weights Matrix [out, in]) 和 **b** (Bias Vector [out])。
    *   **角色**: 特征提取 / 信息融合。纯线性的（只能画直线）。
*   **ReLU Activation (`f(x) = max(0, x)`)**:
    *   **角色**: “开关”或“折痕”。引入 **non-linearity**（非线性）。
    *   **为什么需要**: 如果没有 ReLU，堆叠 100 层 Linear layer 在数学上等价于只有 1 层 Linear。ReLU 允许网络“弯曲”直线以拟合复杂曲线。
*   **Residual Connections (ResNet)**:
    *   **概念**: **Output = Layer(x) + x**。
    *   **为什么**: 解决深层网络中的 gradient vanishing（梯度消失）问题。
    *   **"Learning the Residual"**: 网络不需要从头创造输出，只需要学习输入所需的*差异*（修正/微调）。在草稿上修改比从白纸画一幅名画容易得多。
*   **Layer & Activation Family (家族谱系)**:
    *   **Activation Functions (激活函数)**: "The Benders" (把直线掰弯)。
        *   **ReLU**: 标准选择。简单粗暴 (负数变0)。
        *   **Sigmoid / Tanh**: 老派选择。将数值压缩到 (0,1) 或 (-1,1)。常用于输出层概率。
        *   **GELU / Swish**: 现代选择 (Transformer标配)。比 ReLU 更平滑，在 0 附近有弯曲。
    *   **Computation Layers (计算层)**: "The Feature Extractors" (提取特征)。
        *   **`nn.Linear` (Dense)**: 全连接。直球对决，适合独立特征 (如 Robot State)。
        *   **`nn.Conv2d` (Convolution)**: 卷积。扫描仪，适合图像 (提取纹理/边缘)。参数共享，大大减少参数量。
        *   **`nn.LSTM` / `nn.RNN` (Recurrent)**: 循环。有记忆池，适合序列 (时间序列/文本)。
        *   **Attention (Transformer)**: 注意力。动态查询 (Query-Key-Value)，适合长距离依赖 (ChatGPT核心)。

### 7. Loss Functions (The Teacher's Grading Rubric)
*   **MSE (Mean Squared Error)**:
    *   **公式**: **Loss = Mean( (y_pred - y_true)² )**。
    *   **适用场景**: **Regression**（回归 - 连续数值，如 Torque扭矩, Temperature温度）。
    *   **为什么平方?**: 消除负号，并重重惩罚较大的 errors。
*   **Cross Entropy (CE)**:
    *   **公式**: **Loss = -log(prob_correct)**。
    *   **适用场景**: **Classification**（分类 - 概率，如 Cat vs Dog）。
    *   **核心特征**: **Explosive Gradient**（梯度爆炸）。如果模型自信地预测错误（prob ≈ 0），loss 会趋向无穷大，迫使模型立即修正。
    *   **Vs MSE**: 对于分类错误，如果结合 Sigmoid/Softmax，MSE 太“温和”（导致 gradient vanishing）。CE 提供强劲的、线性的 gradient 信号。

### 8. Optimization (The Guide)
*   **Optimizer's Job**: 决定 **step size**（步长）和 **direction**（方向）以最小化 Loss。它**不**是“挑选”参数；它更新 **ALL**（所有）参数。
*   **SGD vs Adam**:
    *   **SGD**: “盲人徒步者”。只根据当前的坡度下山。容易卡在平坦区域。
    *   **Adam**: “聪明徒步者”。使用 **Momentum**（惯性/动量）冲过平坦点，并使用 **Adaptive Learning Rate**（自适应学习率/方差）在陡峭或颠簸地形上减速。
*   **Learning Rate**: 步长。太大 = overshooting（跳过头）；太小 = 永远跑不完。

### 9. Frameworks & Hardware (The Infrastructure)
*   **Tensor**:
    *   Numpy Array + **GPU Support** + **Autograd**（自动微分）。
    *   深度学习框架的“血液”。
*   **VRAM**:
    *   **Video RAM**（显存）。GPU 上的高速内存（TB/s 级带宽）。
    *   `.to("cuda")` 将数据从慢速 System RAM 搬运到快速 VRAM。
*   **PyTorch vs JAX Details (Framework War)**:
    *   **PyTorch**:
        *   **Philosophy**: **OOP + Dynamic Graph (Eager Execution)**. "What you see is what you get."
        *   **Pros**: 极其灵活，调试方便 (Python pdb)，生态最成熟（HuggingFace, GitHub 代码库最多）。
        *   **Cons**: Python 解释器开销大，在极小算子或极大规模并行时有性能瓶颈。
    *   **JAX** (Google's "New Religion"):
        *   **Philosophy**: **Functional + Static Compile (XLA)**. "Describe the math, then compile it."
        *   **Core 1: Autograd**: 支持对任意 Python 函数求高阶导数（不仅是神经网络）。
        *   **Core 2: XLA (Accelerated Linear Algebra)**: 编译器。将 Python 代码瞬间编译成极优化的 GPU/TPU 机器码。
        *   **The "Magic Trio" (三大法宝)**:
            *   **`@jit`**: 即时编译。消除 Python 开销，全速运行。
            *   **`vmap` (Vectorization)**: 自动向量化。写处理*一个*样本的代码 -> 自动变成处理*一万个*样本的代码。消灭 Batch 维度痛点。
            *   **`pmap` (Parallelization)**: 自动并行。一行代码分发到 8 张 GPU。
        *   **Sim-to-Real Killer App**:
            *   **Differentiable Physics (Brax / MJX)**: 全 GPU 物理仿真。
            *   **Speed**: 单卡并行跑 **1,000,000+** 个机器人环境。不再需要在 CPU(Physics) 和 GPU(Net) 之间搬运数据。将训练时间从几天缩短到几分钟。
