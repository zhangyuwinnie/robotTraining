import gymnasium as gym
import time

def main():
    # Helper to check if using MuJoCo or classic control
    # But user specifically asked for MuJoCo
    env_name = "InvertedPendulum-v4" 
    
    print(f"Creating environment: {env_name}")
    try:
        env = gym.make(env_name, render_mode="human")
    except gym.error.NameNotFound:
        print(f"Error: {env_name} not found. Please ensure gymnasium[mujoco] is installed.")
        return
    except Exception as e:
        print(f"Error creating environment: {e}")
        return

    observation, info = env.reset(seed=42)
    
    print("Starting simulation loop...")
    for _ in range(1000):
        action = env.action_space.sample()  # random action
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            observation, info = env.reset()

        time.sleep(0.01) # Slow down to make it visible
        
    env.close()
    print("Simulation finished.")

if __name__ == "__main__":
    main()
