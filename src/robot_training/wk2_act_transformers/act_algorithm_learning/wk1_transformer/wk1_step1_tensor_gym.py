import torch

def tensor_gym():
    print("=== 1. Initialization ===")
    # Create random tensor x of shape (4, 10, 64)
    # B=Batch, T=Time, C=Channel
    B, T, C = 4, 10, 64
    x = torch.randn(B, T, C)
    print(f"Original shape x: {x.shape}")
    assert x.shape == (4, 10, 64)

    print("\n=== 2. Multi-head Split ===")
    n_head = 8
    head_dim = C // n_head  # Should be 8
    print(f"n_head: {n_head}, head_dim: {head_dim}")
    
    # Reshape to (Batch, Time, n_head, head_dim)
    # Note: We use view() which requires contiguous memory, or reshapes if possible
    x_view = x.view(B, T, n_head, head_dim)
    print(f"View shape: {x_view.shape}")
    assert x_view.shape == (4, 10, 8, 8)

    print("\n=== 3. Transpose (The 'Shuffle') ===")
    # Goal: (Batch, n_head, Time, head_dim)
    # We swap Time (dim 1) and Head (dim 2)
    x_transposed = x_view.transpose(1, 2)
    print(f"Transposed shape: {x_transposed.shape}")
    
    # Why? We want 'Head' to be part of the "Batch" dimension logically.
    # We want to process each head independently across all time steps.
    # Now the last two dims are (Time, Head_Dim), suitable for matmuls.
    assert x_transposed.shape == (4, 8, 10, 8)

    print("\n=== 4. Broadcast (The 'Magic') ===")
    # Create a mask of (10, 10), e.g., for attention masking
    mask = torch.zeros(10, 10)
    
    # The plan asks to add it to a (4, 8, 10, 10) tensor.
    # Note: Our current x_transposed is (4, 8, 10, 8).
    # In real Attention, we compute Q @ K.T -> (B, H, T, T).
    # Let's simulate that Score matrix shape.
    scores = torch.randn(B, n_head, T, T) 
    print(f"Simulated Scores shape: {scores.shape}") # (4, 8, 10, 10)
    print(f"Mask shape: {mask.shape}")               # (10, 10)
    
    # Broadcasting happens here:
    # Mask (10, 10) is automatically expanded to (1, 1, 10, 10) 
    # to match (Batch, Head, 10, 10).
    masked_scores = scores + mask
    print(f"Masked scores shape: {masked_scores.shape}")
    assert masked_scores.shape == (4, 8, 10, 10)
    
    print("\n✅ Tensor Gym check passed!")

if __name__ == "__main__":
    tensor_gym()
