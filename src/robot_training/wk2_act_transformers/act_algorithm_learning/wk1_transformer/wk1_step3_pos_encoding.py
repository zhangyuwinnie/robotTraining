import torch
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
import numpy as np

# Set random seed for reproducibility
torch.manual_seed(42)

def scaled_dot_product_attention(q, k, v):
    """
    Computes Q @ K^T / sqrt(d_k) -> Softmax -> @ V
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    attn_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, v)
    return output, attn_weights

def get_sinusoidal_pe(max_len, d_model):
    """
    Generates Sinusoidal Positional Encoding.
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    pe = torch.zeros(max_len, d_model)
    print(f"Generated PE matrix shape: {pe.shape}")
    print('pe', pe)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    print('position', position)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    print('div_term', div_term)
    
    pe[:, 0::2] = torch.sin(position * div_term)
    print('pe[:, 0::2]', pe[:, 0::2])
    print('pe shape', pe.shape)
    pe[:, 1::2] = torch.cos(position * div_term)
    print('pe[:, 1::2]', pe[:, 1::2])
    
    return pe

def run_step3_demo():
    print("=== Step 3: Positional Encoding Exploration ===\n")

    # Hyperparameters
    B, T, C = 1, 3, 4
    
    # 1. Validate "Colorblindness" (Permutation Invariance)
    print("--- 1. Validation: Attention is 'Colorblind' to Order ---")
    x = torch.randn(B, T, C)
    
    # Define simple projections (Identity for simplicity to isolate Attention mechanic, 
    # or random linear layers detailed in Step 2. Let's use Identity to be crystal clear.)
    # Actually, let's use random projections to simulate a real layer.
    W_q = torch.nn.Linear(C, C, bias=False)
    W_k = torch.nn.Linear(C, C, bias=False)
    W_v = torch.nn.Linear(C, C, bias=False)
    
    # Helper to run attention
    def run_attn_on_x(input_tensor):
        Q = W_q(input_tensor)
        K = W_k(input_tensor)
        V = W_v(input_tensor)
        return scaled_dot_product_attention(Q, K, V)

    # Base Output
    out_original, _ = run_attn_on_x(x)
    
    # Shuffle Input
    perm_indices = torch.randperm(T)
    x_shuffled = x[:, perm_indices, :]
    print(f"Original indices: {torch.arange(T)}")
    print(f"Shuffled indices: {perm_indices}")
    
    # Run Attention on Shuffled Input
    out_shuffled, _ = run_attn_on_x(x_shuffled)
    
    # Un-shuffle the output to compare with original
    # We want to see if out_shuffled is just the permuted version of out_original
    # If out_shuffled == out_original[:, perm_indices, :], then it's equivariant.
    # This means the layer processed each token exactly the same way regardless of where it was.
    
    out_shuffled_reordered = torch.zeros_like(out_shuffled)
    # To compare, we need to map the shuffled output back to original positions?
    # Actually, simpler check:
    # Does out_shuffled MATCH out_original shuffled?
    target_out = out_original[:, perm_indices, :]
    
    diff = (out_shuffled - target_out).abs().max().item()
    print(f"\nDifference between (Attention(Shuffled)) and (Shuffled(Attention(Original))): {diff:.6f}")
    
    if diff < 1e-5:
        print(">> CONCLUSION: The output vectors permuted exactly following the input.")
        print(">> This means the Attention mechanism has NO idea about absolute positions.")
        print(">> 'Dog bites Man' vs 'Man bites Dog': calculated relations are identical, just in different slots.")
    else:
        print(">> SOMETHING IS WRONG.")

    # 2. Add Positional Encoding
    print("\n--- 2. Injecting Position Information (Sinusoidal PE) ---")
    pe = get_sinusoidal_pe(max_len=T, d_model=C)
    print(f"Generated PE matrix shape: {pe.shape}")
    
    # Add PE to x
    # Note: PE is usually (T, C), x is (B, T, C). Broadcast adds it to every sample in batch.
    x_pos = x + pe.unsqueeze(0)
    
    print("Added PE to input x. Now the vectors carry positional signal.")
    
    # 3. Visualization
    print("\n--- 3. Visualizing PE Matrix ---")
    plt.figure(figsize=(10, 6))
    plt.imshow(pe.numpy(), cmap='RdBu', aspect='auto')
    plt.colorbar(label='PE Value')
    plt.title(f"Sinusoidal Positional Encoding (T={T}, d_model={C})")
    plt.xlabel("Embedding Dimension (Channel)")
    plt.ylabel("Time Step (Position)")
    
    output_path = "wk1_step3_pe_heatmap.png"
    plt.savefig(output_path)
    print(f"Heatmap saved to {output_path}")
    print("Observe the 'wave' patterns. Low frequencies (left) vs High frequencies (right).")

if __name__ == "__main__":
    run_step3_demo()
