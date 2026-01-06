import torch
import torch.nn as nn
import torch.nn.functional as F

def demo_mlp_vs_transformer():
    print("=== 1. Setup: Two People (Tokens) ===")
    # Token 1: [100, 0] (High Signal in Feature 1)
    # Token 2: [0, 100] (High Signal in Feature 2)
    x = torch.tensor([
        [[100.0, 0.0],   # Person 1
         [0.0, 100.0]]   # Person 2
    ]) # Shape: [Batch=1, Time=2, Dim=2]
    print(f"Input X:\n{x[0]}\n")

    print("=== 2. MLP Encoder (The Blender / 搅拌机) ===")
    # Context: Like in CVAE MNIST, we flatten the sequence first.
    # Flatten: [Batch, 4]
    x_flat = x.flatten(start_dim=1) 
    print(f"Flattened Input: {x_flat[0]}")
    
    # Linear Layer that compresses to 2 dimensions
    mlp = nn.Linear(4, 2)
    # Forced weights to simulate "Averaging"
    # Weight shape (2, 4). 
    with torch.no_grad():
        mlp.weight.fill_(0.25) # Just takes 25% of everything
        mlp.bias.fill_(0)
        
    y_mlp = mlp(x_flat)
    print(f"MLP Output (1 Vector): {y_mlp[0]}")
    print("-> Result: Identity lost. We got a 'mixed' vector. We don't know who had 100 originally.\n")

    print("=== 3. Transformer (The Interaction / 鸡尾酒会) ===")
    # Self-Attention Logic
    # Let's say Q = K = V = X for simplicity (No projections)
    Q = x
    K = x
    V = x
    
    # 1. Calculate Relationship (Attention Scores)
    # Score = Q @ K.T
    scores = torch.bmm(Q, K.transpose(1, 2)) / 10.0 # Scale down for softmax
    print(f"Attention Scores (Relationships):\n{scores[0]}")
    # (Row 1, Col 2) tells how much Person 1 cares about Person 2
    
    # 2. Weights
    attn_weights = F.softmax(scores, dim=-1)
    print(f"Attention Weights (Probabilities):\n{attn_weights[0]}")
    
    # 3. Aggregation (Value Mixing)
    y_transformer = torch.bmm(attn_weights, V)
    print(f"Transformer Output (2 Vectors):\n{y_transformer[0]}")
    print("-> Result: We still have 2 rows!")
    print("   Row 1 is mostly Person 1 (plus some info from Person 2).")
    print("   Row 2 is mostly Person 2 (plus some info from Person 1).")
    print("   Everyone kept their 'seat', but now has global context.")

if __name__ == "__main__":
    demo_mlp_vs_transformer()
