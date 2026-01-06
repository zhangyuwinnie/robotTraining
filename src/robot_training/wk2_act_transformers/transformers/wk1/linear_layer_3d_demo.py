import torch
import torch.nn as nn

def explain_linear_3d():
    print("=== Linear Layer 3D Input Demo ===\n")
    
    # 1. Input x: Batch=2, Time=4, Feature=3
    # Imagine 2 robots, each doing a 4-step movement, with 3 joints.
    x = torch.randn(2, 4, 3)
    
    # Let's set specific values for the first step of the first robot to match our previous example
    x[0, 0] = torch.tensor([1.0, 2.0, 3.0])
    
    print(f"Input x Shape: {x.shape}")
    print(f"Input x[0, 0] (Batch 0, Time 0): {x[0, 0]}\n")
    
    # 2. Linear Layer (In=3, Out=3)
    layer = nn.Linear(3, 3)
    
    # Set the same simple weights as before
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([
            [1.0, 0.0, 0.0], 
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0]
        ]))
        layer.bias.copy_(torch.tensor([0.0, 10.0, 100.0]))
        
    # 3. Calculation
    y = layer(x)
    
    print(f"Output y Shape: {y.shape}")
    print(f"Output y[0, 0] (Batch 0, Time 0): {y[0, 0]}\n")
    
    print("--- Conclusion ---")
    print("Is y[0, 0] same as our 2D example? Yes.")
    print("Did dimensions 0 (Batch) and 1 (Time) change? No.")
    print("Rule: Linear layer only transforms the LAST dimension. It applies the SAME weights to every time step independently.")

if __name__ == "__main__":
    explain_linear_3d()
