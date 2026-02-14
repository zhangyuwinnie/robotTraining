# Week 3 Step 1: 策略梯度 (Policy Gradients) 理论

## 1. "Pong from Pixels" 直觉
(基于 Andrej Karpathy 的博客)

**场景**：你想教一个神经网络玩经典的 Pong 游戏（打乒乓球）。你不告诉它物理规则、球的运动轨迹或任何策略。你只告诉它：这局“赢了”或者“输了”。

- **输入 (Input)**：屏幕的原始像素（通常是当前帧减去上一帧，以捕捉运动信息）。
- **网络 (Network)**：一个简单的 MLP（策略网络 Policy Network）。
- **输出 (Output)**：向上移动 (`UP`) 的概率（相对于向下移动）。例如，$P(\text{UP}) = 0.7$。

### 它是如何学习的 (信用分配 Credit Assignment)
1.  **采样 (Rollout)**：让 Agent 玩一局游戏。它根据当前的概率分布随机采样动作。
2.  **结果 (Outcome)**：假设它玩了 100 步，最终**赢了** (+1 奖励)。
3.  **更新 (Update)**：我们把这 100 步的所有动作都拿出来，告诉网络：“不管你刚才做了什么，那是对的。下次多做点。”
    - 哪怕第 50 步是一个很烂的操作，但只要最终结果是赢，我们就鼓励它。
    - 在数百万局游戏中，“坏动作”虽然有时会被鼓励，但长期来看它们会导致输球（负奖励）；而“好动作”会持续导致赢球。最终，由于统计规律，好动作的概率会上升。

## 2. 数学核心：`log_prob * reward`

目标函数 $J(\theta)$ 的梯度近似公式为：

$$ \nabla_\theta J(\theta) \approx \sum_{t} \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot R_t $$

让我们拆解它的物理意义：

### (奖励 Reward)
 $$R_t$$
- **概念**：“评论家”或“老师”。
- **值**：正数（好，如 +1）或负数（坏，如 -1）。
- **作用**：决定了更新的**方向**和**幅度**。
    - 如果 $R > 0$：我们要**增加**做出动作 $a_t$ 的概率。
    - 如果 $R < 0$：我们要**减少**做出动作 $a_t$ 的概率。

### (梯度向量)
$$\nabla \log \pi(a|s)$$
- **概念**：在参数空间中，让动作 $a_t$ 发生的概率**变大**的方向。
- **为什么要取对数 (Log)?**：数学求导方便，但直觉上它根据当前的概率对更新进行了缩放（如果概率已经接近 1 或 0，学习速度会变慢，Log 使得梯度更平滑）。

### 两者相乘：`log_prob * reward`
- **翻译成人话**：“沿着让这个动作概率变大的方向推一把（更新参数），推的力度取决于结果有多好。”
- **监督学习类比**：
    - 在监督学习中，`Target` 是固定的（例如：图片 -> “猫”）。
    - 在强化学习中，`Target` 是一个移动的靶子：“假设我刚才做的动作是对的（如果奖励是正的）”。

## 3. 为什么叫 "REINFORCE"?
因为我们字面上是在**强化 (Reinforcing)** 那些导致高奖励的动作。这是“试错法 (Trial and Error)”在数学上最简单的形式化表达。

## 4. 第一性原理推导：The "Log-Derivative Trick" (魔法的来源)

这一节将解释我们是如何从“目标”一步步推导出“梯度公式”的。

### 第一步：定义目标 (What do we want?)
我们的目标是最大化 **期望奖励 (Expected Reward)** $J(θ)$。

**J(θ) = E[R(τ)] = Sum( P(τ|θ) * R(τ) )**

*   **τ (Tau)**: 是一条完整的轨迹 (Trajectory)。
*   **P(τ|θ)**: 在当前网络参数 θ 下，走出这条轨迹的概率。
*   **R(τ)**: 这条轨迹的总奖励。
*   **Sum**: 我们把所有可能轨迹加起来（积分）。

### 第二步：求梯度 (How to update?)
我们想知道参数 θ 该往哪个方向变，才能让 $J(θ)$ 变大。所以我们对 θ 求导：

**∇J(θ) = ∇ Sum( P(τ|θ) * R(τ) )**

因为 R(τ) 只是环境给的分数，不仅跟参数 θ 无关，而且 R 本身甚至不可导（比如游戏规则）。
所以导数只作用在概率 P 上：

**∇J(θ) = Sum( ∇P(τ|θ) * R(τ) )**

### 第三步：被卡住了 (The Problem)
现在我们得到了一个求和公式： `Sum( ∇P * R )`。
**问题是**：我们无法算这个 Sum。因为可能的轨迹有无穷多条，我们没法遍历。
我们需要把它变回 **期望 (Expectation)** 的形式 `E[...]`，这样就可以通过采样（玩几次游戏）来近似。
期望的定义是 `Sum( P * ... )`。
但现在我们手里是 `Sum( ∇P * ... )`。我们缺一个 P！

### 第四步：Log-Derivative Trick (魔法时刻)
利用这个恒等式：
**∇P = P * (∇P / P) = P * ∇log(P)**
*(因为 log(x) 的导数是 1/x，根据链式法则 ∇log(P) = ∇P / P)*

我们把这个恒等式代入上面的公式：

**∇J(θ) = Sum( [P(τ|θ) * ∇log(P(τ|θ))] * R(τ) )**

现在，把 `P(τ|θ)` 提出来看，这就是一个期望的形式了！

**∇J(θ) = E[ ∇log(P(τ|θ)) * R(τ) ]**

### 第五步：从轨迹 (Trajectory) 到单步 (Step) —— 为什么环境不用求导？
现在你可能有一个疑问：`P(τ|θ)` 是整条轨迹的概率，包含了两部分：
1.  **策略 (Policy)**: $\pi(a_t|s_t)$ —— 你的网络决定的（跟 $\theta$ 有关）。
2.  **物理 (Dynamics)**: $P(s_{t+1}|s_t, a_t)$ —— 环境决定的（跟 $\theta$ 无关，比如重力）。

展开公式：
**P(τ) = P(s_0) · Π [ π(a_t|s_t) · P(s_{t+1}|s_t, a_t) ]**

取对数 (**Log**) 后，乘法变成了加法：
**log P(τ) = log P(s_0) + Σ log π(a_t|s_t) + Σ log P(s_{t+1}|s_t, a_t)**

关键时刻来了！我们对 $\theta$ **求导**：
*   $P(s_0)$ 还没开始玩，跟 $\theta$ 无关 -> 导数为 0。
*   $P(s_{t+1})$ 是物理引擎，跟 $\theta$ 无关 -> 导数为 0。
*   **只有 $\pi(a_t|s_t)$ 跟 $\theta$ 有关！**

所以：
**∇ log P(τ|θ) = Σ ∇ log π(a_t|s_t)**

这就是为什么我们只需要算每一步 `log_prob` 的梯度，加起来，就是整条轨迹的梯度。我们不需要知道物理世界的重力是多少，也不需要对环境建模。这就是 **Model-Free RL** 的精髓。

### 结论
这就变成了我们可以用代码写的公式：
1.  **E[...]**: 去玩游戏，采样几条轨迹 (Monte Carlo)。
2.  **R(τ)**: 算算这局得了多少分。
3.  **∇log(P)**: 算算 log_prob 的梯度。

这就是为什么公式里会出现 Log。它是为了把“梯度的求和”强行凑成“期望”，从而让我们能用采样的方法去训练。

**直观理解 (The "Aha!" Moment):**
- $\nabla \log \pi(a|s)$ 是一个向量，指示**“如何修改参数能让动作 a 的概率变大”**。
- $R_i$ 是一个标量权重。
- 如果 $R_i$ 是正的，我们就顺着这个向量走（增加概率）。
- 如果 $R_i$ 是负的，我们就逆着这个向量走（减少概率）。
- **这就是为什么我们不需要 Reward 可导！** 我们只需要 Probability 可导。

## 5. REINFORCE (PG) vs PPO: 这是一个进化的关系

严谨地说，**PG (Policy Gradient)** 是一类算法的总称。
**PPO (Proximal Policy Optimization)** 是 PG 家族中目前最强的“孙子辈”算法。

- **Grandpa (Week 3 Step 1)**: **REINFORCE** (Vanilla PG)
    - 也就是你现在写的简单的 `log_prob * reward`。
    - **缺点**: 非常不稳定。如果步子迈大了（Learning Rate 太大），模型会瞬间崩溃，而且再也救不回来。

- **Grandson (Week 3 Step 2)**: **PPO**
    - 核心思想依然是 Policy Gradient。
    - **升级**: 它加了一个“安全带” (Clip)。它限制了每次参数更新的幅度，不允许模型突变。
    - **地位**: 它是目前 OpenAI, Anthropic 训练 ChatGPT 的默认算法。

**一句话总结**: PPO 就是 **带了安全刹车的 PG**。

## 6. PPO 在 LLM 中的位置：RLHF (Reinforcement Learning from Human Feedback)

你提到的 SFT 和 RLHF 是训练 ChatGPT/Claude 的三个标准阶段。PPO 仅用于**第三阶段**。

1.  **SFT (Supervised Fine-Tuning) - 监督微调**
    -   **方法**: 既然有了输入 `User: Hello`，人工写一个标准答案 `Assistant: Hi`。用 Next Token Prediction (Week 5 的内容) 去把 Loss 降到最小。
    -   **类比**: **"Imitation Learning (BC)"** (Week 1 Step 1)。老师写一行，你抄一行。这就像你录制了人类玩游戏的视频，让机器人模仿。
    -   **局限**: 只能学会“怎么说话”，学不会“哪句话更好”。

2.  **Reward Modeling - 奖励模型**
    -   **方法**:让模型生成两句话 A 和 B，让人类去选“哪个更好”。训练一个 `Reward Model (RM)` 来模仿人类的喜好。
    -   **类比**: **"Critic / Teacher"**。它不写代码，它只负责打分。

3.  **RLHF (PPO) - 强化学习**
    -   **方法**: 这一步才用 **PPO**。
    -   **流程**:
        1.  LLM 生成一个回复 (Action)。
        2.  RM 给这个回复打个分 (Reward)。
        3.  PPO 根据这个分，去更新 LLM 的参数 (Policy Update)。
    -   **为什么用 PPO?**: 因为我们希望 LLM 的回答能得到高分，但又不能**胡乱说话**（离 SFT 的基准太远）。PPO 的 "Clip" 机制正好保证了模型在探索高分答案时，不会变成一个只会讨好人类的“疯子”。

**结论**: PPO 是让 LLM 从“会说话”进化到“讨人喜欢”的关键技术。它是**后训练 (Post-training)** 阶段皇冠上的明珠。

## 7. 数学附录：哪怕概率低，为什么还能被选到？(Categorical Sampling)

你问的代码 `m.sample()` 是如何实现的？
其实它用的是最经典的 **Inverse Transform Sampling (逆变换采样)**。

**例子**：
假设 `probs = [0.2, 0.8]` (向左 20%，向右 80%)。

1.  **画一根长度为 1 的线段 (CDF - 累积分布)**：
    *   区间 `[0.0, 0.2)` 分给 **Action 0 (Left)**。
    *   区间 `[0.2, 1.0)` 分给 **Action 1 (Right)**。

2.  **掷骰子**:
    *   生成一个 0 到 1 之间的随机数 $u \sim \text{Uniform}(0, 1)$。
    *   比如 $u = 0.15$。它落在 `[0.0, 0.2)` 区间。$\rightarrow$ **选中 Left**。
    *   比如 $u = 0.60$。它落在 `[0.2, 1.0)` 区间。$\rightarrow$ **选中 Right**。

    *   比如 $u = 0.60$。它落在 `[0.2, 1.0)` 区间。$\rightarrow$ **选中 Right**。

**关键点**：
即使向左的概率只有 0.2，只要你的随机数 $u$ 足够小 (运气足够好)，你依然会选择向左。这就是 **Exploration (探索)** 的来源。如果没有这个 sample，我们永远只会选概率最大的那个，那就变成僵化的机器人了。

## 8. 梯度具体是怎么算的？(The Invisible Thread)

当你说 `loss.backward()` 时，PyTorch 实际上顺着那根**隐形的线**往回跑（Chain Rule 链式法则）。

假设：
1. 网络输出 `probs = [p_left, p_right]`。
2. 你选了 **Left**，所以 `log_prob = log(p_left)`。
3. 这一局结果很好，`Reward = +10`。
4. Loss 定义为 `L = -log(p_left) * 10`。

**求导过程 (dL/dθ)**：
我们想知道：**为了减小 Loss，网络的参数 θ 应该怎么变？**

**dL/dθ = (dL/dp_left) * (dp_left/d_logits) * (d_logits/dθ)**

1.  **第一步 (Loss 对 p_left)**:
    **dL/dp_left = -10 * (1 / p_left) = -10 / p_left**
    *   看！奖励 **10** 直接变成了梯度的**倍数**。
    *   因为有一个负号（我们是做 Gradient Descent 最小化 Loss），所以梯度方向是**负的**。
    *   这意味着：我们要**增加** **p_left** 的值。

2.  **第二步 (p_left 对 权重)**:
    *   梯度顺着 Softmax -> Linear Layer 一路传回去，告诉每一个权重矩阵：“嘿，因为你的贡献，导致 $p_{\text{left}}$ 太小了，赶紧变大点！”

这就是为什么 `m.log_prob(action)` 必须连着计算图。只有连着，这串链式法则才能通到最底层的 Linear Layer。

OpenAI、Anthropic 用的 PPO 正是在“后训练 (Post-training)”阶段。

我在 
wk3_pg_theory.md
 中为你补充了这一块拼图。现在你可以把机器人学习 (Robot Learning) 和大语言模型 (LLM) 的训练完全对应起来了：

1. Pre-training (预训练)
LLM: 读万卷书。学习预测 Next Token。
Robot: 还没学到这一步 (属于 Week 5 VLA 的内容)。
2. Post-training (后训练) —— 这里是你提到的术语
这个阶段分为两步，刚好对应你的机器人学习路径：

Step 1: SFT (Supervised Fine-Tuning)
术语: 监督微调。
做什吗: 人类写好高质量问答，让模型去模仿。
对应 Robot: Week 1 & 2 的 BC / ACT。你自己录制数据，机器人模仿你。它是 "Imitation Learning"。
Step 2: RLHF (Reinforcement Learning from Human Feedback)
术语: 基于人类反馈的强化学习。
做什吗: 模型生成答案，人类打分 (Reward)，然后用 PPO 去强化高分答案。
对应 Robot: Week 3 的 RL (Policy Gradient / PPO)。机器人自己试错，环境给分数 (Reward)，机器人自我进化。
结论： 你现在学习的 REINFORCE / PPO，正是训练 ChatGPT 变得“高情商”、“符合人类价值观”的核心算法 (RLHF)。你是通过最简单的机器人案例 (CartPole) 在学习这个最通用的核心逻辑。

