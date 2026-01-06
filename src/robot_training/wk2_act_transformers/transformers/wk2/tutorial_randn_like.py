import torch

def main():
    print("=== Tutorial: torch.randn_like ===\n")

    # 1. The Template Tensor (The "Mold")
    # Let's make a template that is NOT standard.
    # Shape: (2, 3), Values: Huge (1000), Dtype: float64
    template = torch.full((2, 3), 1000.0, dtype=torch.float64)
    print(f"1. Template Tensor:\n   Shape: {template.shape}\n   Dtype: {template.dtype}\n   Values:\n{template}\n")

    # 2. Using randn_like
    # It copies Shape and Dtype, but fills with Standard Normal (Mean=0, Std=1)
    noise = torch.randn_like(template)
    print(f"2. Output of randn_like(template):\n   Shape: {noise.shape} (Copied!)\n   Dtype: {noise.dtype} (Copied!)\n   Values (Standard Normal, NOT 1000):\n{noise}\n")

    # 3. Verification of "Standard Normal"
    print("3. Statistical Verification (Large Batch):")
    large_template = torch.zeros(10000)
    large_noise = torch.randn_like(large_template)
    print(f"   Mean (should be ~0): {large_noise.mean().item():.4f}")
    print(f"   Std  (should be ~1): {large_noise.std().item():.4f}")
    
    # 4. What happens without _like? (The Hard Way)
    print("\n4. The Hard Way (Manual Equivalent):")
    # You have to manually specify everything
    manual_noise = torch.randn(template.shape, dtype=template.dtype, device=template.device)
    print("   torch.randn(template.shape, dtype=..., device=...) works the same, but gives you RSI (Repetitive Strain Injury).")

if __name__ == "__main__":
    main()
