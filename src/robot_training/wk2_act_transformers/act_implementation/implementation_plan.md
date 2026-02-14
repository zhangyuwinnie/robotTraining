# ACT 实施计划 (进阶版): 直接进入 Sim-to-Sim
*(Revised Plan based on your completed Algorithm Learning)*

## 🚀 现状回顾
你已经完成了：
1.  **CVAE 原理**: `wk2_step2_cvae_mnist.py` (理解了条件生成和 Latent Space)。
2.  **ACT 架构**: `wk4_min_act/min_act.py` (理解了 Transformer 维度流向)。

**结论：** 不需要再做 `Toy CVAE` 或 `Mini ACT` 的重复练习。我们现在的唯一目标是：**将这些积木拼在一起，让 Pendulum 动起来！**

---

## 📅 进阶计划: The "Sim-to-Sim" Integration

我们将直接进入原计划的 Step 3。这也是最难的一步：工程化落地。

### Step 1: 数据管道改造 (Data Pipeline)
**目标:** ACT 需要预测未来 *k* 步 (`chunk_size`)，而不仅仅是下一步。
- **文件:** `act_implementation/act_dataset.py` (新建)
- **任务:**
    1.  重用 Week 1 的 `gen_data.py` 数据。
    2.  实现 `EpisodicDataset`。
    3.  **核心逻辑 (`__getitem__`)**:
        - 输入 `idx`。
        - 输出 `qpos` (当前关节状态)。
        - 输出 `action_sequence` (从 `idx` 到 `idx + k` 的动作)。
        - **Padding**: 如果这回合还剩 3 步结束，但 $k=20$，怎么凑够 20 步？(通常做法：复制最后一步)。

### Step 2: 训练循环 (Training Loop)
**目标:** 写一个真正的训练脚本，加载数据，跑 ACT 的 Forward 和 Backward。
- **文件:** `act_implementation/act_train.py` (新建)
- **任务:**
    1.  Import 你写好的 `min_act.py` (我们可以把 `min_act.py` 复制过来稍微改改，比如加上 `state_dim` 配置)。
    2.  编写 Loss 计算：`L1_Loss + beta * KL_Loss`。
    3.  **监控**: 打印 Loss 曲线。如果 KL Loss 暴涨或变成 0，说明有问题（Posterior Collapse）。

### Step 3: 推理与执行 (Inference & Evaluation)
**目标:** 实现 Temporal Ensembling (时间集成) 或 Receding Horizon Control。
- **文件:** `act_implementation/act_eval.py` (新建)
- **逻辑:**
    1.  环境给 `obs`。
    2.  模型吐出 `actions` (20步)。
    3.  **执行策略**:
        - **简单版 (RHC)**: 只执行第 1 步，扔掉后面 19 步。下一帧再重新预测。
        - **平滑版 (Temporal Ensembling)**: *Tony Zhao 原版做法*。维护一个指数加权平均，综合过去几次预测的结果。
    4.  **可视化**: 依然画出 Pendulum 的角度曲线，看它是否比纯 BC 更稳。

---

## 🛠 目录结构更新

```
act_implementation/
├── act_dataset.py      # [NEW] 数据分块逻辑
├── act_train.py        # [NEW] 训练脚本
├── act_eval.py         # [NEW] 推理与可视化
├── min_act.py          # [COPY] 从 act_algorithm_learning 复制过来
└── implementation_plan.md
```

## 📝 待办清单
- [ ] **1. 数据准备**: 复制 `min_act.py` 到当前目录。
- [ ] **2. Dataset 实现**: 编写 `act_dataset.py` 并测试 `__getitem__` 形状。
- [ ] **3. 训练**: 编写 `act_train.py` 并在 Pendulum 数据上跑通。
- [ ] **4. 验证**: 编写 `act_eval.py` 验证控制效果。
