import gymnasium as gym
import numpy as np

def main():
    # 1. Create the environment
    # render_mode="human" allows you to see the cartpole logic (if running locally with display)
    # For headless servers, use render_mode=None or "rgb_array"
    env = gym.make('CartPole-v1', render_mode="human")
    
    # 2. Reset the environment
    # 'state' (or observation) is what the robot sees.
    # _ is info (not used usually)
    state, info = env.reset()
    
    print("="*50)
    print(f"State Shape: {state.shape}")
    print(f"State Example: {state}")
    print("Meaning: [Cart Position, Cart Velocity, Pole Angle, Pole Angular Velocity]")
    print("="*50)
    
    # 3. Action Space
    action_space = env.action_space
    print(f"Action Space: {action_space}")
    print(f"Action Meaning: 0 = Push Left, 1 = Push Right")
    print("="*50)
    
    # 4. Run one loop (The "Drunk" Agent)
    print("Starting Drunk Agent Loop...")
    total_reward = 0
    for step in range(100):
        # Randomly sample an action (0 or 1)
        action = env.action_space.sample()
        
        # Execute the action
        next_state, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        print(f"Step {step}: Action={action}, Reward={reward}, Total={total_reward}")
        
        if terminated or truncated:
            print(f"Episode finished early! Final Score: {total_reward}")
            break
            
    print("Done. Setup verified.")

if __name__ == "__main__":
    main()
