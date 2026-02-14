import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os
from minimal_diffusion import get_data

# ==========================================
# MLP Policy Baseline
# Goal: Demonstrate "Mode Averaging"
# Task: Given x, predict y. (y = f(x))
# Loss: MSE(y_pred, y_true)
# ==========================================

class MLPPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        # Input: x (1 dim), Output: y (1 dim)
        self.net = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)

def train_mlp():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Get Data (Double Moon)
    # data: [Batch, 2] (x, y)
    data = get_data(2000).to(device)
    
    # Split into Input (x) and Target (y)
    # We want to learn the policy: y = pi(x)
    X_train = data[:, 0:1] # Input: x column
    Y_train = data[:, 1:2] # Target: y column
    
    model = MLPPolicy().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    
    print("Training MLP Baseline...")
    for epoch in range(1001):
        # Full batch gradient descent for simplicity
        y_pred = model(X_train)
        loss = loss_fn(y_pred, Y_train)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
            
    return model

def visualize_comparison(mlp_model):
    device = next(mlp_model.parameters()).device
    
    # 1. Get Ground Truth Data for background
    data = get_data(1000).cpu().numpy()
    
    # 2. Generate MLP Predictions
    # Create a grid of x values to draw the "Policy Line"
    x_grid = torch.linspace(-1.2, 2.2, 200).view(-1, 1).to(device)
    with torch.no_grad():
        y_pred = mlp_model(x_grid).cpu().numpy()
    
    x_grid = x_grid.cpu().numpy()
    
    # Plot
    plt.figure(figsize=(6, 6))
    
    # Background: Truth
    plt.scatter(data[:, 0], data[:, 1], alpha=0.3, s=10, label='Ground Truth (Double Moon)')
    
    # Foreground: MLP Prediction
    plt.plot(x_grid, y_pred, color='red', linewidth=3, label='MLP Prediction (MSE Loss)')
    
    plt.title("Failure Mode: MLP Averaging")
    plt.legend()
    
    # Save
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(script_dir, 'mlp_comparison.png')
    plt.savefig(save_path)
    print(f"Saved comparison to {save_path}")

if __name__ == "__main__":
    model = train_mlp()
    visualize_comparison(model)
