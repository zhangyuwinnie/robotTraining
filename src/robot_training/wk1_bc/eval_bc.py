import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np
import os

# 1. Define the Brain (Must match training)
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1)  # Output torque
        )

    def forward(self, x):
        return self.net(x)

def eval_bc(model_path="/Users/yu/Desktop/test/XLeRobot/wk3_robot_training/bc_policy.pth", num_episodes=20):
    # 2. Load Model
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found.")
        return

    device = torch.device("cpu") # Inference on CPU is fast enough
    model = MLP().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Loaded model from {model_path}")
    
    # 3. Setup Environment
    # render_mode="human" will pop up a window. 
    # If running on a headless server, use "rgb_array" or None.
    # We'll use None for now to just check rewards, but you can change to "human" to see it.
    env = gym.make("Pendulum-v1", render_mode="human")
    
    print(f"Running {num_episodes} episodes...")
    
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        ep_reward = 0
        steps = 0
        
        while not (done or truncated):
            print(ep,steps)
            # Prepare input
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)
            
            # Predict action
            with torch.no_grad():
                action = model(obs_tensor).item()
            
            # Clip action (Pendulum expects -2 to 2)
            action = np.clip(action, -2.0, 2.0)
            
            # Step
            obs, reward, done, truncated, _ = env.step([action])
            ep_reward += reward
            steps += 1
            
        print(f"Episode {ep+1}: Reward = {ep_reward:.2f}, Steps = {steps}")
        
    env.close()

if __name__ == "__main__":
    eval_bc()
