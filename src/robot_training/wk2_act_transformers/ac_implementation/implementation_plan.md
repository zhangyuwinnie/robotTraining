# 实施计划 - 动作分块 (Action Chunking) (第 2 周，第 1 步)

**目标：** 修改第 1 周的行为克隆 (Behavior Cloning, BC) 代码，使其预测**未来动作序列** ($a_t, a_{t+1}, \dots, a_{t+k}$) 而不是单个动作 ($a_t$)。这是 ACT (Action Chunking with Transformers) 的基础。

## 需要用户审查
> [!IMPORTANT]
> **分块大小 ($k$)：** 我建议在摆 (Pendulum) 任务中使用 $k=20$。这代表 1 秒的未来动作（假设 20Hz 控制）。
> **执行策略：** 对于这一步，我们将使用**后退视界控制 (Receding Horizon Control, RHC)**，即 $m=1$。这意味着我们会验证序列预测，但在最简单的情况下，我们只执行第一个动作并重新规划。或者，为了在没有时间集成 (Temporal Ensembling) 的情况下更清楚地看到“平滑”效果，我们可以执行 $m=k$（开环执行 $k$ 步），但这对于摆任务可能会不稳定。我建议先实现预测器，然后再尝试不同的执行策略。

## 建议的更改

### 1. 数据生成 (`gen_data.py`)
我们需要保留回合 (episode) 结构以构建有效的序列。
- **当前：** 将所有步骤展平为单个数组。
- **更改：** 将 `dones`（布尔值）或 `episode_ends` 与 `obs` 和 `act` 一起保存。这允许训练加载器知道回合在哪里结束，从而在创建分块时不会越界。

### 2. 模型架构 (`train_bc.py`)
- **修改 `MLP` 类：**
    - 输入：相同（状态 $s_t$，维度=3）
    - 输出：从 `dim=1` 更改为 `dim=k`（例如 20）。
    - 输出表示序列 $[a_t, a_{t+1}, \dots, a_{t+k-1}]$。

### 3. 训练逻辑 (`train_bc.py`)
- **数据集 (`BlockChunkDataset`)：**
    - 创建一个自定义 `Dataset` 类，该类：
        - 接收 `obs`、`act` 和 `dones`。
        - `__getitem__(index)` 返回：
            - 输入：`obs[index]`
            - 目标：`act[index : index+k]`
        - **填充逻辑：** 如果索引接近回合结束（即剩余步数少于 $k$），则用最后一个有效动作填充目标序列（或用零填充，但重复最后一个动作对于稳定性更好）。
- **损失函数：**
    - 仍然是 `MSELoss`，但通过整个序列向量计算。

### 4. 验证 (`eval_bc.py`)
- **推理循环：**
    - 模型输出大小为 $k$ 的向量。
    - **可视化预测：** 打印/绘制预测轨迹与实际轨迹的对比（可选）。
    - **执行：** 取第一个元素 $a_t$ 来步进环境（后退视界控制）。

## 详细的文件更改

### [robot_training/wk2_act_transformers/step1_action_chunking]
我将创建一个新目录 `step1_action_chunking` 以保持第 1 周的代码完整。我将从第 1 周复制 `gen_data.py`、`train_bc.py`、`eval_bc.py` 并对其进行修改。

#### [NEW] [gen_data.py](file:///Users/yu/Desktop/test/XLeRobot/robot_training/wk2_act_transformers/step1_action_chunking/gen_data.py)
- 更新 `collect_data` 以保存 `dones`。

#### [NEW] [train_bc.py](file:///Users/yu/Desktop/test/XLeRobot/robot_training/wk2_act_transformers/step1_action_chunking/train_bc.py)
- 定义 `CHUNK_SIZE = 20`。
- 更新 `MLP` 输出大小。
- 实现 `BlockChunkDataset`。
- 更新训练循环以使用新的数据集。

#### [NEW] [eval_bc.py](file:///Users/yu/Desktop/test/XLeRobot/robot_training/wk2_act_transformers/step1_action_chunking/eval_bc.py)
- 加载分块预测模型。
- 执行动作（最初仅 $a_0$）。

## 验证计划
1.  **生成数据：** 运行 `gen_data.py` 以创建包含 `dones` 的新数据集。
2.  **训练：** 运行 `train_bc.py` 并确保损失收敛。
3.  **评估：** 运行 `eval_bc.py` 并观察摆是否完成了任务。
