# One-Pager: MuJoCo CartPole with Anti-Interference

This document summarizes the implementation of a Reinforcement Learning agent for the MuJoCo-based Inverted Pendulum (CartPole), featuring anti-interference capabilities and visualization.

## 🎯 Project Goal
Develop a robust control policy for the Inverted Pendulum system using MuJoCo physics engine, capable of withstanding external disturbances.

## 🛠️ Implementation Details

### 1. Environment
- **Engine**: MuJoCo (via `gymnasium[mujoco]`)
- **Environment ID**: `InvertedPendulum-v4`
- **Observation Space**: 4-dimensional (Cart Pos, Cart Vel, Pole Angle, Pole Vel) (Technically Gymnasium wrappers might vary slightly, but core state is 4D).
- **Action Space**: Continuous 1D (Force on cart).

### 2. Algorithm
- **Method**: Policy Gradient (REINFORCE) with Baseline (Standardization).
- **Policy Network**: Gaussian Policy (Neural Network outputting Mean, learning LogStd).
    - `Input`: Observation (4)
    - `Hidden`: 128 (ReLU)
    - `Output`: Action Mean (1) + Action LogStd (1)

### 3. Anti-Interference Mechanism
During visualization/evaluation, we inject random external forces directly into the simulation physics:
```python
env.unwrapped.data.xfrc_applied[2, 0] = force_magnitude
```
- **Frequency**: 5% probability per step.
- **Magnitude**: Uniform random in `[-5, 5]`.
- **Target**: The Pole body (Index 2 in `InvertedPendulum-v4` XML).

## 🚀 How to Run

### Installation
Ensure you have the dependencies installed:
```bash
uv sync 
# or 
pip install -e .
```

### Run Demo (Verify Environment)
```bash
python src/robot_training/mujoco_demo.py
```
*Expected*: A window opens showing the pole swaying (random actions).

### Run Training & Visualization
```bash
python src/robot_training/train.py
```
*Expected*:
1.  Training log prints to console.
2.  Every 50 episodes, a visualization window opens.
3.  You will see the pole balancing, and occasionally getting "pushed" by invisible forces (Anti-Interference).

## 📊 Results (Preliminary)
- **Initial Phase**: Random policy falls quickly.
- **Training Phase**: Agent learns to balance the pole.
- **Interference**: The agent should demonstrate recovery from small pushes. Strong pushes might still topple it (requires more training/robustness).

---
*Created by Antigravity*
