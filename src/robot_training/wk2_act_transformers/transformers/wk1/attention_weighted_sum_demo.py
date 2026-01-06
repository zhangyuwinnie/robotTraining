import torch

def demo_weighted_sum():
    print("=== Attention Weighted Sum Demo (Output = Weights @ V) ===\n")

    # 1. Value (V) - The Information
    # Imagine 3 words (Tokens), each has a 2-dim embedding.
    # Token A (Red):   [10, 0]
    # Token B (Green): [0, 10]
    # Token C (Blue):  [5, 5]
    V = torch.tensor([
        [10.0, 0.0],
        [0.0, 10.0],
        [5.0,  5.0]
    ])
    print(f"Values (Information Source):\n{V}\n")

    # 2. Attention Weights (Probabilities)
    # Imagine we are calculating the output for Token A (Row 0).
    # It pays attention to A, B, C with some probabilities.
    
    # Scene 1: Narcissism (Only look at self)
    w1 = torch.tensor([1.0, 0.0, 0.0])
    out1 = w1 @ V
    print(f"Scene 1 (Only self): {w1} @ V = {out1}")
    print("-> Result is exactly Token A.\n")

    # Scene 2: Mixing (Look at A and B equally)
    w2 = torch.tensor([0.5, 0.5, 0.0])
    out2 = w2 @ V
    print(f"Scene 2 (Mix A & B): {w2} @ V = {out2}")
    print("-> Result is [5, 5]. A blend of Red and Green.\n")

    # Scene 3: Context (Look at everyone)
    w3 = torch.tensor([0.2, 0.2, 0.6])
    out3 = w3 @ V
    # Calculation: 
    # 0.2 * [10, 0] = [2, 0]
    # 0.2 * [0, 10] = [0, 2]
    # 0.6 * [5, 5]  = [3, 3]
    # Sum:          = [5, 5]
    print(f"Scene 3 (Complex Mix): {w3} @ V = {out3}")
    print("-> Result is a weighted average of all information.\n")
    
    # 3. Full Matrix Operation (Batch)
    # If we do this for all 3 tokens at once:
    # Row 0: Focuses on A (Self)
    # Row 1: Focuses on B (Self)
    # Row 2: Focuses on A and B (Mix)
    full_weights = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.0]
    ])
    full_out = full_weights @ V
    print(f"Full Matrix Output:\n{full_out}")

if __name__ == "__main__":
    demo_weighted_sum()
