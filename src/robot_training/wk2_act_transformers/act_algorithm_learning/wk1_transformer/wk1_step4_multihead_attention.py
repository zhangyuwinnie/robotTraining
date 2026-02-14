import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def manual_multihead_attention():
    print("=== Manual Multi-Head Attention Demo ===\n")

    # --- 1. Setup ---
    B, T, C = 2, 4, 8  # Batch=2, Time=4, Channel=8
    n_head = 2         # We split 8 channels into 2 heads
    d_k = C // n_head  # Each head gets 4 dim (head_dim)
    
    print(f"Input Shape: (B={B}, T={T}, C={C})")
    print(f"Config: n_head={n_head}, head_dim={d_k}\n")
    
    # Fake Input
    x = torch.randn(B, T, C)
    
    # Projections (Wq, Wk, Wv) - note shape is still (C, C)
    # The split happens AFTER projection
    W_q = nn.Linear(C, C)
    W_k = nn.Linear(C, C)
    W_v = nn.Linear(C, C)
    
    # --- 2. Projection (Linear Layer) ---
    # Q, K, V are still (B, T, C) here. No split yet.
    Q = W_q(x) # (2, 4, 8)
    K = W_k(x)
    V = W_v(x)
    print(f"1. Projection Done. Q Shape: {Q.shape} (Mixed)")

    # --- 3. Split Heads (The Critical Step) ---
    # Reshape: (B, T, C) -> (B, T, n_head, head_dim)
    # Transpose: -> (B, n_head, T, head_dim)
    # Why transpose? To make n_head adjacent to Batch, so we can parallelize over (B * n_head)
    
    Q = Q.view(B, T, n_head, d_k).transpose(1, 2) # (2, 2, 4, 4)
    K = K.view(B, T, n_head, d_k).transpose(1, 2)
    V = V.view(B, T, n_head, d_k).transpose(1, 2)
    print(f"2. Split Heads Done. Q Shape: {Q.shape} (Parallel Universes)")
    print("   (Batch, Head, Time, Head_Dim)")

    # --- 4. Scaled Dot-Product Attention ---
    # Now we do attention for each head independently.
    # Matrix Mult: (B, H, T, d_k) @ (B, H, d_k, T) -> (B, H, T, T)
    
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    weights = F.softmax(scores, dim=-1)
    
    print(f"3. Attention Scores: {weights.shape} (Relations)")
    # weights[0, 0] is the Heatmap for Batch 0, Head 0
    # weights[0, 1] is the Heatmap for Batch 0, Head 1 (Totally different relationships!)

    # Aggregation
    # (B, H, T, T) @ (B, H, T, d_k) -> (B, H, T, d_k)
    attn_output = weights @ V
    print(f"4. Weighted Sum Done. Output: {attn_output.shape}")

    # --- 5. Concatenation (Merge Heads) ---
    # Inverse of step 3
    # Transpose back: (B, T, H, d_k)
    # Flatten/View: -> (B, T, C)
    
    attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
    print(f"5. Merge Heads Done. Final Output: {attn_output.shape}")
    
    # --- 6. Final Linear (Output Projection) ---
    # Mixes info from different heads
    W_o = nn.Linear(C, C)
    final_output = W_o(attn_output)
    print(f"6. Output Projection: {final_output.shape}")

if __name__ == "__main__":
    manual_multihead_attention()
