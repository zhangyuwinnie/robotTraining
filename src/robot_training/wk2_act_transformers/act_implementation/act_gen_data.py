import gymnasium as gym
import numpy as np
import os
from robot_training.wk1_bc.gen_data import get_expert_action

def collect_data(num_episodes=50, save_path="data/act_expert_data.npy"):
    env = gym.make("Pendulum-v1", render_mode=None)
    
    observations = []
    actions = []
    episode_ends = [] # Store the index of the last step of each episode
    
    total_steps = 0
    
    print(f"Collecting data for {num_episodes} episodes...")
    
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        ep_reward = 0
        
        while not (done or truncated):
            cos_th, sin_th, th_dot = obs
            theta = np.arctan2(sin_th, cos_th)
            
            action_scalar = get_expert_action(theta, th_dot)
            action = np.array([action_scalar], dtype=np.float32)
            print(action.shape)
            
            observations.append(obs)
            actions.append(action)
            
            obs, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            total_steps += 1
            
        # Record where this episode ended
        episode_ends.append(total_steps)
        print(f"Episode {ep+1}: Reward = {ep_reward:.2f}, Ends at step {total_steps}")
        
    env.close()
    
    observations = np.array(observations)
    actions = np.array(actions)
    episode_ends = np.array(episode_ends)
    
    print(f"Collected {len(observations)} samples.")
    print(f"Obs shape: {observations.shape}")
    print(f"Act shape: {actions.shape}")
    print(f"Episode ends: {episode_ends}")
    
    # Save everything
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, {
        "obs": observations, 
        "act": actions, 
        "episode_ends": episode_ends
    })
    print(f"Saved to {save_path}")

if __name__ == "__main__":
    collect_data()
