# Week 2: State of the Art — ACT & Transformers

## 🎯 目标 (Goal)
解决 Behavior Cloning (BC) 中的 **“抖动” (Jitter)** 和 **“误差累积” (Error Accumulation)** 问题。
学习目前 Stanford 和 Tesla Optimus 都在用的主流技术。

## 🧠 第一性原理 (First Principles)
**核心思想 (Core Idea):** 不要预测下一步，要预测未来的一连串动作 (**Action Chunking**)。

传统的 BC 往往只预测下一个时间步的动作 $a_t$。由于并没有对“动作的连贯性”进行建模，模型输出的动作在时间轴上往往是不平滑的，且微小的误差会随着时间迅速累积。
**ACT** 的解决思路是：一次推理，输出未来的 $k$ 步动作 $\{a_t, a_{t+1}, ..., a_{t+k}\}$。既然这一串动作是同时生成的，它们内部自然保持了平滑和协调。

---

## 📅 学习计划 (The Plan)

### Step 1: 理解 Action Chunking
*   **任务 (Task):** 修改 Week 1 的 BC 代码。
*   **改变 (Change):** 不再只输出 $a_t$，而是输出 $a_t, a_{t+1}, ..., a_{t+k}$。
*   **观察 (Action):** 这是 ACT (Action Chunking with Transformers) 的雏形。你会发现机器人的动作瞬间变得平滑了。

### Step 2: 复现 ALOHA / ACT 的核心逻辑
*   **任务 (Task):** 阅读 Tony Zhao (Stanford) 的 ACT 论文代码。
*   **实践 (Action):** 尝试在一个简单的 2D 机械臂环境（如 `PushT`）中跑通 ACT。
*   **重点 (Focus):** 重点看 **CVAE (Conditional VAE)** 部分。
    *   *为什么要加噪音？* 为了处理 **多模态 (Multimodality)**。在同一个状态下，人可能有两种不同的正确操作（比如向左绕开障碍物或向右绕开）。简单的回归模型会取平均值（直直撞向障碍物），而 CVAE 允许模型采样出其中一种合理的轨迹。
*   **资料 (Resources):**
    *   Paper: *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (Tony Zhao)
    *   Code: Search "ALOHA mobile github"

### Step 3: Diffusion Policy (The New Standard)
*   **概念 (Concept):** 像生成图片一样生成动作。
*   **学习资料 (Learning Material):**
    *   **核心原理 (First Principles):** 阅读 [First Principles of Diffusion](./difusion/1_diffusion_intuition.md)。
    *   **动手实现 (Implementation):** 运行 `python difusion/minimal_diffusion.py` 来亲自体验如何从噪音中“雕刻”出数据。
*   **Action:** 运行代码，观察 `diffusion_result.png`，理解为什么"去噪"比"直接预测"更适合多模态任务。
*   **地位:** 这是目前最 SOTA (State of the Art) 的方法，比 ACT 更鲁棒。
