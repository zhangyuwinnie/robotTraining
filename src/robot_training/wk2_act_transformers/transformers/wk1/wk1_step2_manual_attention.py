import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import math

def manual_attention_demo():
    print("=== 1. Input Preparation ===")
    B, T, C = 1, 10, 64
    x = torch.randn(B, T, C)
    print(f"Input x: {x.shape}")

    print("\n=== 2. Projections (Q, K, V) ===")
    # In real transformers, these are learnable weights.
    # Wq, Wk, Wv would project x to d_head.
    # For simplicity, let's just project to the same dimension C.
    W_q = torch.nn.Linear(C, C)
    W_k = torch.nn.Linear(C, C)
    W_v = torch.nn.Linear(C, C)

    Q = W_q(x) # (B, T, C)
    K = W_k(x) # (B, T, C)
    V = W_v(x) # (B, T, C)
    print(f"Q, K, V shapes: {Q.shape}")
    
    print("\n=== 3. Attention Scores (The 'Matmul') ===")
    # Formula: Scores = Q @ K.T
    # Q: (B, T, C)
    # K: (B, T, C) -> We need (B, C, T) for matmul
    
    # transpose(1, 2) swaps T and C
    K_transposed = K.transpose(1, 2) 
    print(f"K.T shape: {K_transposed.shape}")
    
    # (B, T, C) @ (B, C, T) -> (B, T, T)
    scores = Q @ K_transposed
    print(f"Raw Scores (QK^T) shape: {scores.shape} -> (Batch, Time, Time)")
    
    # Why (T, T)? 
    # Because for every time step i, we look at every time step j.
    # row i contains the "relevance scores" of all steps j to step i.

    print("\n=== 4. Scaling (The 'Stabilizer') ===")
    d_k = C
    scores = scores / math.sqrt(d_k)
    print("Scores scaled by 1/sqrt(d_k)")

    print("\n=== 5. Softmax (The 'Probabilities') ===")
    # We apply softmax along the LAST dimension (Time).
    # This makes the attention weights for each query sum to 1.0
    attn_weights = F.softmax(scores, dim=-1)
    print(f"Attention Weights shape: {attn_weights.shape}")
    
    # Sanity check: Row 0 should sum to 1
    row_sum = attn_weights[0, 0, :].sum().item()
    print(f"Sum of first row weights: {row_sum:.4f} (Should be ~1.0)")

    print("\n=== 6. Aggregation (The 'Mix') ===")
    # Weights (B, T, T) @ V (B, T, C) -> (B, T, C)
    # For each step, we compute a weighted sum of V vectors.
    output = attn_weights @ V
    print(f"Output shape: {output.shape} -> Same as Input (B, T, C)")

    # === Visualization ===
    print("\n=== 7. Visualization ===")
    plt.figure(figsize=(6, 5))
    # We detach() to remove gradient info, squeeze() to remove Batch dim (1, T, T) -> (T, T)
    plt.imshow(attn_weights[0].detach().numpy(), cmap='viridis')
    plt.colorbar(label='Attention Weight')
    plt.title("Self-Attention Weights (T x T)")
    plt.xlabel("Key Position (Source)")
    plt.ylabel("Query Position (Target)")
    
    # Save the plot
    output_path = "wk1_step2_heatmap.png"
    plt.savefig(output_path)
    print(f"Heatmap saved to {output_path}")

if __name__ == "__main__":
    manual_attention_demo()
