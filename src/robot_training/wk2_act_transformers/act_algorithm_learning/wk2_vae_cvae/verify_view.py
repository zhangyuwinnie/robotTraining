import torch

def main():
    # Simulate a batch of 64 images, 1 channel, 28x28
    batch_size = 64
    x = torch.randn(batch_size, 1, 28, 28)
    print(f"Original Shape: {x.shape} (Total elements: {x.numel()})")

    # Case 1: Standard Flatten
    x_flat = x.view(-1, 784)
    print(f"Flatten Shape:  {x_flat.shape}")

    # Case 2: Your Proposal
    x_custom = x.view(-1, 196, 4)
    print(f"Custom Shape:   {x_custom.shape}")
    
    # Verification
    if x_custom.shape[0] == 64:
        print("\n✅ Verified: Batch size 64 is preserved correctly.")
    
    # Another example: What if we mess up the numbers?
    try:
        x_fail = x.view(-1, 100) # 100 doesn't divide 784 evenly
    except Exception as e:
        print(f"\n❌ Fail Case: view(-1, 100) -> {e}")

if __name__ == "__main__":
    main()
