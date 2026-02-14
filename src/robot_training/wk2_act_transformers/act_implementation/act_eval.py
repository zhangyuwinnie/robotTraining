import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

try:
    from robot_training.wk2_act_transformers.act_implementation.min_act import ACT
except ImportError:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from min_act import ACT

def eval_act(render=False):
    # Config
    CHUNK_SIZE = 20
    HIDDEN_DIM = 256
    LATENT_DIM = 32
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Stats
    stats_path = "data/act_stats.pth"
    if not os.path.exists(stats_path):
        print("Stats file not found. Run training first.")
        return
        
    stats = torch.load(stats_path)
    obs_mean = stats["obs_mean"].to(DEVICE)
    obs_std = stats["obs_std"].to(DEVICE)
    act_mean = stats["act_mean"].to(DEVICE)
    act_std = stats["act_std"].to(DEVICE)
    
    # Load Model
    model = ACT(
        action_dim=1, 
        joint_dim=3, 
        hidden_dim=HIDDEN_DIM, 
        latent_dim=LATENT_DIM,
        n_heads=4,
        n_layers=2,
        chunk_size=CHUNK_SIZE
    ).to(DEVICE)
    
    model_path = "data/act_pendulum_model.pth"
    if not os.path.exists(model_path):
        print("Model file not found. Run training first.")
        return
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    print("Model loaded.")
    
    # Eval Loop
    env = gym.make("Pendulum-v1", render_mode="human" if render else None)
    num_episodes = 5
    
    all_rewards = []
    
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        ep_reward = 0
        step = 0
        
        obs_history = []
        
        while not (done or truncated):
            # Prepare Input
            # Obs: [3] -> [1, 3]
            qpos_numpy = obs
            qpos = torch.from_numpy(qpos_numpy).float().to(DEVICE).unsqueeze(0)
            
            # Normalize Obs
            qpos = (qpos - obs_mean) / obs_std
            
            # Inference (No actions passed, z sampled internally)
            # Actually, standard ACT Policy inference sets z to 0?
            # Or samples?
            # Theoretically, efficient ACT inference uses determinism (z=0) for mean behavior,
            # or samples if we want diversity.
            # min_act code samples from N(0,1) if actions=None.
            # Let's stick to sampling.
            
            with torch.no_grad():
                pred_actions, _, _ = model(qpos, actions=None)
            
            # pred_actions: [1, 20, 1]
            
            # Receding Horizon Control (RHC)
            # Take just the first action
            raw_action = pred_actions[0, 0, :] # [1]
            
            # Un-normalize Action
            action = raw_action * act_std + act_mean
            action = action.cpu().numpy()
            
            # Step
            obs, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            step += 1
            obs_history.append(obs)
            
        print(f"Episode {ep+1}: Reward = {ep_reward:.2f}")
        all_rewards.append(ep_reward)
        
    env.close()
    print(f"Average Reward: {np.mean(all_rewards):.2f}")
    
    # Plot last episode trajectory
    obs_history = np.array(obs_history)
    # Theta = arctan2(sin, cos)
    thetas = np.arctan2(obs_history[:, 1], obs_history[:, 0])
    plt.figure()
    plt.plot(thetas, label="Theta")
    plt.axhline(0, color='r', linestyle='--', label="Upright")
    plt.title("Pendulum Trajectory (Last Episode)")
    plt.legend()
    plt.savefig("data/eval_trajectory.png")
    print("Trajectory plot saved to data/eval_trajectory.png")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    
    eval_act(render=args.render)
