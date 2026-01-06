import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os

# 1. Define the Brain (MLP)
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

def train_bc(data_path="data/expert_data.npy", save_path="bc_policy.pth", epochs=1000):
    # 2. Load Data
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return
        
    data = np.load(data_path, allow_pickle=True).item()
    obs = data["obs"]
    act = data["act"]
    
    # Convert to Tensor
    obs_tensor = torch.FloatTensor(obs)
    act_tensor = torch.FloatTensor(act)
    
    print(f"Loaded data: {obs_tensor.shape} -> {act_tensor.shape}")
    
    # 3. Setup Training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # On Mac M1/M2, we could use "mps" but for this small net, cpu is fine and less hassle.
    # device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    model = MLP().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    obs_tensor = obs_tensor.to(device)
    act_tensor = act_tensor.to(device)
    
    # 4. Training Loop
    print("Starting training...")
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Forward pass
        pred_act = model(obs_tensor)
        
        # Compute Loss
        loss = criterion(pred_act, act_tensor)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}")
            
    # 5. Save Model
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train_bc()
