#### Week 3: Reinforcement Learning — The "Discovery" Engine

目标： 当没有人类数据时怎么办？让机器人自己学。

核心思想： Credit Assignment (信用分配) —— 这一步走对了，是因为 3 秒前的那个动作吗？

- **Step 1: Policy Gradients (REINFORCE) — 从零构建**
    
    *Musk/Karpathy Principle*: Don't just import PPO. Build the crudest possible thing that works, then optimize.
    
    - **Level 0: The "Drunk" Agent**
        - **任务**: 写一个随机输出动作的脚本，跑通 `CartPole-v1`。
        - **目的**: 验证环境安装正确，理解 `obs` 和 `action` 的 shape。
        - **Check**: `obs` 是 (4,), `action` 是 0 或 1。
        
    - **Level 1: The "Lucky" Agent (Raw REINFORCE)**
        - **任务**: 实现 `reinforce.py`。
        - **Hard Core Mode**: 先**不要**加 `returns` 的归一化 (normalization)。
        - **观察**: 训练曲线是不是震荡得很厉害？Why? 因为 Reward 都是正的 (+1)，网络只是在拼命提高**所有**动作的概率，看谁提高得快。
        
    - **Level 2: The "Stable" Agent (Adding Baseline)**
        - **任务**: 加入 `returns = (returns - mean) / std`。
        - **原理**: 这就是 "Advantage" 的雏形。告诉网络：“这个动作比**平均水平**好多少？”而不是“它是正的吗？”
        - **观察**: Loss 曲线瞬间平滑，收敛速度加快。
    
    - **Theory Check**: 阅读 `wk3_pg_theory.md` 中的 "Log-Derivative Trick" 推导。确保你能手推为什么 Reward 不需要可导。
        
- **Step 2: PPO (Proximal Policy Optimization)**
    
    - **任务：** 理解目前工业界（OpenAI, Anthropic, Robotics）最常用的 RL 算法。
        
    - **Action:** 为什么 PG 会训练崩？因为步子跨大了。PPO 限制了更新幅度。找一个 CleanRL 的单文件 PPO 实现阅读。
        
    - **资料：** _CleanRL (GitHub)_ —— 这是最符合 Karpathy 风格的 RL 库，代码极其可读。
        
- **Step 3: Sim-to-Real 的概念**
    
    - **任务：** 思考在仿真里训练好的 RL 模型，放到真机上为什么会挂？
        
    - **Action:** 学习 Domain Randomization (域随机化)。在仿真里把摩擦力、重力、颜色都随机变一变，模型为了适应混乱，就会变得鲁棒。
    