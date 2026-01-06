# Implementation Plan - Action Chunking (Week 2, Step 1)

**Goal:** Modify the Week 1 Behavior Cloning (BC) code to predict a **sequence of future actions** ($a_t, a_{t+1}, \dots, a_{t+k}$) instead of a single action ($a_t$). This is the foundation of ACT (Action Chunking with Transformers).

## User Review Required
> [!IMPORTANT]
> **Chunk Size ($k$):** I propose using $k=20$ for the pendulum task. This represents 1 second of future actions (assuming 20Hz control).
> **Execution Strategy:** For this step, we will use **Receding Horizon Control (RHC)** with $m=1$. This means we verify the sequence prediction, but in the simplest case, we execute the first action and re-plan. Alternatively, to see the "smoothness" effect more clearly without Temporal Ensembling, we can execute $m=k$ (open loop for $k$ steps), but that might be unstable for Pendulum. I recommend implementing the predictor first, and we can experiment with execution.

## Proposed Changes

### 1. Data Generation (`gen_data.py`)
We need to preserve episode structure to construct valid sequences.
- **Current:** Flattens all steps into a single array.
- **Change:** Save `dones` (boolean) or `episode_ends` alongside `obs` and `act`. This allows the training loader to know where episodes terminate so it doesn't cross boundaries when creating chunks.

### 2. Model Architecture (`train_bc.py`)
- **Modify `MLP` class:**
    - Input: Same (State $s_t$, dim=3)
    - Output: Changed from `dim=1` to `dim=k` (e.g., 20).
    - The output represents the sequence $[a_t, a_{t+1}, \dots, a_{t+k-1}]$.

### 3. Training Logic (`train_bc.py`)
- **Dataset (`BlockChunkDataset`):**
    - Create a custom `Dataset` class that:
        - Takes `obs`, `act`, and `dones`.
        - `__getitem__(index)` returns:
            - Input: `obs[index]`
            - Target: `act[index : index+k]`
        - **Padding Logic:** If the index is near the end of an episode (i.e., less than $k$ steps remaining), pad the target sequence with the last valid action (or zeros, but repeating last action is better for stability).
- **Loss Function:**
    - Still `MSELoss`, but calculated over the entire sequence vector.

### 4. Verification (`eval_bc.py`)
- **Inference Loop:**
    - Model outputs a vector of size $k$.
    - **Visualizing Predictions:** print/plot the predicted trajectory vs actual (optional).
    - **Execution:** Take the first element $a_t$ to step the environment (Receding Horizon Control).

## Detailed File Changes

### [robot_training/wk2_act_transformers/step1_action_chunking]
I will create a new directory `step1_action_chunking` to keep Week 1 code intact. I will copy `gen_data.py`, `train_bc.py`, `eval_bc.py` from Week 1 and modify them.

#### [NEW] [gen_data.py](file:///Users/yu/Desktop/test/XLeRobot/robot_training/wk2_act_transformers/step1_action_chunking/gen_data.py)
- Update `collect_data` to save `dones`.

#### [NEW] [train_bc.py](file:///Users/yu/Desktop/test/XLeRobot/robot_training/wk2_act_transformers/step1_action_chunking/train_bc.py)
- Define `CHUNK_SIZE = 20`.
- Update `MLP` output size.
- Implement `BlockChunkDataset`.
- Update training loop to use the new Dataset.

#### [NEW] [eval_bc.py](file:///Users/yu/Desktop/test/XLeRobot/robot_training/wk2_act_transformers/step1_action_chunking/eval_bc.py)
- Load the chunk-predicting model.
- Execute actions (initially just $a_0$).

## Verification Plan
1.  **Generate Data:** Run `gen_data.py` to create a new dataset with `dones`.
2.  **Train:** Run `train_bc.py` and ensure loss converges.
3.  **Eval:** Run `eval_bc.py` and observe if the pendulum solves the task.
