import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import time

# --- Policies ---
class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, act_dim)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        # Continuous action space for InvertedPendulum: action is in [-3, 3]
        # We'll output mean and std for a normal distribution
        # But wait, REINFORCE for continuous action is a bit more complex.
        # Let's start with a simple deterministic policy + noise or 
        # a Gaussian policy.
        # For simplicity in "Step 1", let's use a Gaussian policy where we learn the mean
        # and keep std fixed or learned.
        
        # Actually, let's output the mean directly.
        mean = self.fc2(x)
        return mean

class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim)) # Learnable log_std

    def forward(self, x):
        x = F.relu(self.fc1(x))
        mean = self.mean_head(x)
        std = torch.exp(self.log_std)
        return mean, std

# --- Anti-Interference ---
def apply_disturbance(env, force_magnitude=1.0):
    """
    Applies a random external force to the pole.
    In MuJoCo, we can access env.unwrapped.data.xfrc_applied
    Index 1 is usually the pole (Index 0 is the world, Index 1 is the cart/pole depending on xml).
    For InvertedPendulum:
    body 0: world
    body 1: cart
    body 2: pole
    """
    if not hasattr(env.unwrapped, 'data'):
        return

    # Apply force to the pole (body index 2)
    # xfrc_applied is (n_bodies, 6) -> [force_x, force_y, force_z, torque_x, torque_y, torque_z]
    env.unwrapped.data.xfrc_applied[2, 0] = force_magnitude # Apply force in x-direction
    

# --- Training Loop ---
def train(env_name="InvertedPendulum-v4", num_episodes=1000, render_interval=50):
    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    
    policy = GaussianPolicy(obs_dim, act_dim)
    optimizer = optim.Adam(policy.parameters(), lr=1e-3)
    
    gamma = 0.99
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        episode_rewards = []
        log_probs = []
        
        done = False
        while not done:
            obs_tensor = torch.tensor(obs, dtype=torch.float32)
            mean, std = policy(obs_tensor)
            dist = torch.distributions.Normal(mean, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum()
            
            # Action for env
            action_np = action.detach().numpy()
            
            next_obs, reward, terminated, truncated, _ = env.step(action_np)
            done = terminated or truncated
            
            episode_rewards.append(reward)
            log_probs.append(log_prob)
            obs = next_obs

        # Calculate returns
        returns = []
        G = 0
        for r in reversed(episode_rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8) # Normalize

        # Policy Update
        loss = 0
        for log_prob, G in zip(log_probs, returns):
            loss -= log_prob * G
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if episode % 100 == 0:
            print(f"Episode {episode}, Total Reward: {sum(episode_rewards)}")
            
        # --- Visualization with Interference ---
        if episode % render_interval == 0 and episode > 0:
            visualize(env_name, policy, interference=True)

def visualize(env_name, policy, interference=False):
    print(f"Visualizing... Interference: {interference}")
    env = gym.make(env_name, render_mode="human")
    obs, _ = env.reset()
    done = False
    
    while not done:
        obs_tensor = torch.tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            mean, _ = policy(obs_tensor) # Use mean for deterministic evaluation
            # Or sample? Let's use mean.
            action = mean.numpy()
            
        if interference and np.random.rand() < 0.05: # 5% chance of disturbance
             # Random force between -5 and 5
            force = np.random.uniform(-5, 5)
            # print(f"Applying force: {force:.2f}")
            apply_disturbance(env, force)
        else:
            # Reset force
            if hasattr(env.unwrapped, 'data'):
                env.unwrapped.data.xfrc_applied[2, 0] = 0

        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        time.sleep(0.01)
        
    env.close()

if __name__ == "__main__":
    train()
