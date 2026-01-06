# Week 1: Behavior Cloning (BC) — The "Micrograd" of Robotics

**Goal:** Understand the first principles of Robot Learning by implementing a Behavior Cloning pipeline from scratch.
**Core Philosophy:** Robot Learning is just Image-to-Vector (or State-to-Vector) Regression.

### Step 1: The Expert (Data Generation)
- **Action:** 编写 `gen_data.py`。
- **Logic:** 使用 `gymnasium.make("Pendulum-v1")`。写一个简单的规则：如果杆子在左边，向右推；在右边，向左推（或者直接抄一个现成的 PID 公式）。
- **Output:** 收集 10-20 个 Episode 的数据，存为 `expert_data.npy`。形状应该是 `(N, 3)` (obs) 和 `(N, 1)` (action)。


## Phase 1: Environment & Data Collection (The Dataset)
**Objective:** Generate high-quality "Expert Data" without human inconsistency.

- **Environment:** `Pendulum-v1` (Gymnasium)
    - *Why?* Continuous action space (torque) fits Regression/MSE Loss perfectly. CartPole is discrete (Classification).
- **Expert:** Scripted PID Controller (or Energy-based Rule)
    - *Why?* Human keyboard control is "bang-bang" (noisy). A PID controller provides smooth, optimal state-action pairs $(s, a^*)$.
    - *Action:* Write `gen_data.py` to run the PID expert and save transitions to `expert_data.npy`.
    - *Data Format:* Observations $(N, 3)$ [cos, sin, dot], Actions $(N, 1)$ [torque].

### Step 2: The Brain (Training)
- **Action:** 编写 `train_bc.py`。
- **Network:**
  ```python
  class MLP(nn.Module):
      def __init__(self):
          super().__init__()
          self.net = nn.Sequential(
              nn.Linear(3, 64), nn.ReLU(),
              nn.Linear(64, 64), nn.ReLU(),
              nn.Linear(64, 1)  # Output torque
          )
  ```
- **Training:** 加载 `.npy`，跑 500-1000 个 Epoch。Loss 应该能降到 0.01 以下。

## Phase 2: Policy Network (The Brain)
**Objective:** Train a neural network to mimic the expert function $a = \pi(s)$.

- **Model:** 3-Layer MLP (Multi-Layer Perceptron)
    - *Architecture:* Linear(3→64) → ReLU → Linear(64→64) → ReLU → Linear(64→1).
    - *Framework:* PyTorch (Single file, Karpathy-style).
- **Training:**
    - *Loss Function:* MSE (Mean Squared Error) between Predicted Action and Expert Action.
    - *Optimizer:* Adam.
    - *Action:* Write `train_bc.py` to load `.npy` data and minimize loss.

### Step 3: The Reality Check (Rollout)
- **Action:** 编写 `eval_bc.py`。
- **Observation:** 你的 MLP 能把杆子甩上去并平衡住吗？
- **预期结果:** 大概率能甩上去，但平衡时可能会抖动，或者在某些极端角度下失效（因为专家数据里可能没覆盖到那些状态）。


## Phase 3: Rollout & Verification (The Reality Check)
**Objective:** Test if the cloned policy can control the robot in the wild.

- **Closed-Loop Test:**
    - Run the trained MLP in the `Pendulum-v1` environment.
    - *Metric:* Does it keep the pendulum upright?
- **Covariate Shift Analysis:**
    - Observe if the robot drifts into states not seen in the expert data and fails (the core challenge of BC).
    - *Action:* Write `eval_bc.py` to render the policy in real-time.

## Resources
- **Library:** `gymnasium`, `torch`, `numpy` (No complex RL libs like Stable Baselines).
- **Reading:** *An Algorithmic Perspective on Imitation Learning* (Intro chapters).
