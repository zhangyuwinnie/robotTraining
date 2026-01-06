
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

def ffn_demo():
    print("=== Feed Forward Network (FFN) Demo ===")
    
    # 1. Setup Dimensions
    B, T, C = 1, 10, 64   # Batch, Time, Channel (d_model)
    HIDDEN_DIM = 4 * C    # Usually FFN expands dimension by 4x
    
    x = torch.randn(B, T, C)
    print(f"Input x: {x.shape}") # (1, 10, 64)

    print(f"\n=== Structure ===")
    print(f"1. Expansion: Linear(C -> {HIDDEN_DIM})")
    print(f"2. Activation: ReLU / GELU")
    print(f"3. Projection: Linear({HIDDEN_DIM} -> C)")

    # 2. Define Layers
    w1 = nn.Linear(C, HIDDEN_DIM)
    w2 = nn.Linear(HIDDEN_DIM, C)
    
    # 3. Step-by-Step Execution
    
    # Step 1: Expansion (Up-projection)
    # Allows the model to "think" in a higher dimensional space to disentangle features
    hidden = w1(x) 
    print(f"\nStep 1 (Expansion): {hidden.shape} -> 'Thinking Space'")
    
    # Step 2: Activation (Non-linearity)
    # Without this, two linear layers would just collapse into one linear layer (Matrix A * Matrix B = Matrix C)
    activated = F.relu(hidden) 
    print(f"Step 2 (Activation): {activated.shape} -> 'Filtering Information'")
    
    # Check sparsity (ReLU zeros out negative values)
    sparsity = (activated == 0).float().mean().item()
    print(f"   -> Sparsity (zeros): {sparsity:.2%} of neurons are inactive")

    # Step 3: Projection (Down-projection)
    output = w2(activated)
    print(f"Step 3 (Projection): {output.shape} -> Back to 'Communication Space'")

    # 4. Residual Connection (Crucial!)
    # FFN output is added to original input
    final_output = x + output
    print(f"\nStep 4 (Residual): {final_output.shape} -> Input + FFN(Input)")

    print("\n=== Why do we need this? ===")
    print("Attention: \"I gather information from my neighbors.\" (Mixing T)")
    print("FFN:       \"I process that information individually.\" (Mixing C)")
    
if __name__ == "__main__":
    ffn_demo()
