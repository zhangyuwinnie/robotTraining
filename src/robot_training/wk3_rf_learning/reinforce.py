import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import gymnasium as gym
import numpy as np
from collections import deque

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.softmax(x, dim=1)

class REINFORCE:
    def __init__(self, state_dim, action_dim, learning_rate=1e-2, gamma=0.99):
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.gamma = gamma
        
        # Memory to store trajectory
        self.log_probs = []
        self.rewards = []
        
    def select_action(self, state):
        state = torch.from_numpy(state).float().unsqueeze(0)
        probs = self.policy(state)
        
        # Sample action from distribution
        m = Categorical(probs)
        action = m.sample()
        
        # Store log probability for backprop
        self.log_probs.append(m.log_prob(action))
        
        return action.item()
    
    def finish_episode(self):
        R = 0
        policy_loss = []
        returns = deque()
        
        # Calculate discounted returns (going backwards)
        # Why backwards? Because the reward at step t depends on the future.
        # G_t = r_t + gamma * G_{t+1}
        for r in self.rewards[::-1]:
            R = r + self.gamma * R
            returns.appendleft(R)
            
        returns = torch.tensor(returns)
        
        # Normalize returns (The "Baseline" Trick) - LEVEL 2
        # Uncomment the line below for Level 2: The "Stable" Agent
        returns = (returns - returns.mean()) / (returns.std() + 1e-9)
        
        # Calculate loss: -sum(log_prob * return)
        # This is the direct code implementation of the formula: sum [ log P(a|s) * R ]
        for log_prob, R in zip(self.log_probs, returns):
            policy_loss.append(-log_prob * R)
            
        self.optimizer.zero_grad()
        # Sum all losses and backpropagate
        policy_loss = torch.cat(policy_loss).sum()
        policy_loss.backward()
        self.optimizer.step()
        
        # Clear memory
        self.log_probs = []
        self.rewards = []

def main():
    env = gym.make('CartPole-v1', render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = REINFORCE(state_dim, action_dim)
    
    num_episodes = 500
    running_reward = 10  # Initialize visualization smoothing
    
    print(f"Observation Space: {state_dim}, Action Space: {action_dim}")
    print("Starting training... (Ctrl+C to stop)")

    for i_episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        ep_reward = 0
        
        # 1. Rollout: Play one entire episode
        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            agent.rewards.append(reward)
            ep_reward += reward
            
            state = next_state
            
            if terminated or truncated:
                break
        
        # 2. Learn: Update the Policy Network
        # This is where the magic happens. We look back at the entire episode video tape
        # and say "Good job" or "Bad job" to every single frame.
        agent.finish_episode()
        
        # Logging
        running_reward = 0.05 * ep_reward + (1 - 0.05) * running_reward
        
        if i_episode % 20 == 0:
            print(f'Episode {i_episode}\tLast Reward: {ep_reward:.2f}\tRunning Reward: {running_reward:.2f}')
            
        if running_reward > env.spec.reward_threshold:
            print(f"Solved! Running reward is now {running_reward:.2f} and the last episode runs to {ep_reward:.2f}!")
            break

if __name__ == '__main__':
    main()
