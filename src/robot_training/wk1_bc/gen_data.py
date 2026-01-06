import gymnasium as gym
import numpy as np
import os

def angle_normalize(x):
    return ((x + np.pi) % (2 * np.pi)) - np.pi

def get_expert_action(theta, theta_dot):
    # Energy-based swing up control
    # Potential Energy: P = 1 - cos(theta) (0 at top, 2 at bottom)
    # Kinetic Energy: K = 0.5 * theta_dot^2
    # Total Energy: E = P + K
    # Target Energy: E_target = 0 (upright and still)
    # But wait, gym pendulum defines 0 as upright.
    # Let's check gym docs or observation.
    # Observation: [cos(theta), sin(theta), theta_dot]
    # Theta is 0 at upright.
    
    # Simple Energy Shaping Controller
    # E = 0.5 * theta_dot**2 - (cos(theta) + 1) # This is roughly right, let's tune.
    # Actually, let's use a known working heuristic for Pendulum-v1
    
    # Target: theta=0, theta_dot=0
    # Torque u = -k_p * theta - k_d * theta_dot
    # But theta wraps.
    
    th = angle_normalize(theta)
    
    # PD Controller works well near the top
    k_p = 5.0
    k_d = 2.0
    u = -k_p * th - k_d * theta_dot
    
    # If we are far from top, just pump energy? 
    # Actually, for simple BC, a PD controller that can handle wrap-around 
    # might be enough if we start near top, but Pendulum starts at random.
    # Let's use the energy shaping logic.
    
    # Energy E = 0.5 * th_dot^2 + g * (1 - cos(th))
    # We want E to be E_target = g * (1 - cos(0)) = 0? No.
    # Let's assume standard pendulum dynamics:
    # ml^2 theta_ddot + mgl sin(theta) = u
    # m=1, l=1, g=10.
    # E = 0.5 * theta_dot^2 - 10 * cos(theta).
    # Desired E at top (theta=0, dot=0) is -10.
    
    g = 10.0
    m = 1.0
    l = 1.0
    E = 0.5 * m * (l**2) * (theta_dot**2) + m * g * (np.cos(theta) - 1)
    # Note: gym's potential energy is defined differently usually, but let's stick to physics.
    # At top (theta=0), E = 0.
    # At bottom (theta=pi), E = -2mg = -20.
    
    # Wait, potential energy is usually mgh. h = -l cos theta.
    # Top: h = l. E = mgl.
    # Bottom: h = -l. E = -mgl.
    # Let's define E = 0 at top.
    # E = 0.5 * theta_dot^2 + 10 * (cos(theta) - 1)
    
    # Control law: u = -k * theta_dot * (E - E_desired)
    # This pumps energy until E matches E_desired (0).
    
    E_desired = 0.0
    k_e = 5.0
    
    # If close to top, switch to PD to stabilize
    if np.abs(th) < 0.5 and np.abs(E - E_desired) < 5.0:
        u = -5.0 * th - 2.0 * theta_dot
    else:
        u = -k_e * theta_dot * (E - E_desired)
        
    return np.clip(u, -2.0, 2.0)

def collect_data(num_episodes=20, save_path="expert_data.npy"):
    env = gym.make("Pendulum-v1", render_mode=None)
    
    observations = []
    actions = []
    
    total_steps = 0
    
    print(f"Collecting data for {num_episodes} episodes...")
    
    for ep in range(num_episodes):
        obs, _ = env.reset()
        # obs is [cos(theta), sin(theta), theta_dot]
        
        done = False
        truncated = False
        ep_reward = 0
        
        while not (done or truncated):
            # Extract theta from obs for controller
            # cos_th = obs[0]
            # sin_th = obs[1]
            # theta = arctan2(sin, cos)
            cos_th, sin_th, th_dot = obs
            theta = np.arctan2(sin_th, cos_th)
            
            # Get expert action
            action_scalar = get_expert_action(theta, th_dot)
            print(f"Episode {ep+1}, Step {total_steps}: Action = {action_scalar:.2f}")
            action = np.array([action_scalar], dtype=np.float32)
            
            # Record
            observations.append(obs)
            actions.append(action)
            
            # Step
            obs, reward, done, truncated, _ = env.step(action)
            ep_reward += reward
            total_steps += 1
            
        print(f"Episode {ep+1}: Reward = {ep_reward:.2f}")
        
    env.close()
    
    # Save
    observations = np.array(observations)
    actions = np.array(actions)
    
    print(f"Collected {len(observations)} samples.")
    print(f"Obs shape: {observations.shape}")
    print(f"Act shape: {actions.shape}")
    
    np.save(save_path, {"obs": observations, "act": actions})
    print(f"Saved to {save_path}")

if __name__ == "__main__":
    # Ensure directory exists
    os.makedirs("data", exist_ok=True)
    collect_data(save_path="data/expert_data.npy")
