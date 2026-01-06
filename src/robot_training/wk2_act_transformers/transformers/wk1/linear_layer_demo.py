import torch
import torch.nn as nn

def explain_linear():
    print("=== Linear Layer Math Demo ===\n")
    
    # 1. Input x: Batch=2, Feature=3
    x = torch.tensor([
        [1.0, 2.0, 3.0],  # Sample 1
        [4.0, 5.0, 6.0]   # Sample 2
    ])
    print(f"Input x (Shape {x.shape}):\n{x}\n")
    
    # 2. Linear Layer (In=3, Out=3)
    layer = nn.Linear(3, 3)
    
    # Let's manually set Weight and Bias to simple integers so we can calculate by hand
    # Weight W shape is (Out_Features, In_Features) -> (3, 3)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([
            [1.0, 0.0, 0.0],  # Neuron 1: Only cares about Feature 1
            [0.0, 1.0, 0.0],  # Neuron 2: Only cares about Feature 2
            [1.0, 1.0, 1.0]   # Neuron 3: Sums all features
        ]))
        
        # Bias b shape is (Out_Features) -> (3)
        layer.bias.copy_(torch.tensor([0.0, 10.0, 100.0]))
        
    print(f"Weight W (Shape {layer.weight.shape}):\n{layer.weight}\n")
    print(f"Bias b (Shape {layer.bias.shape}):\n{layer.bias}\n")
    
    # 3. PyTorch Calculation
    y_pytorch = layer(x)
    print(f"Output y (PyTorch):\n{y_pytorch}\n")
    
    # 4. Manual Calculation verification
    # Formula: y = x @ W.T + b
    # x: (2, 3)
    # W.T: (3, 3) (Transpose of Weight)
    # b: (3) (Broadcasted to (2, 3))
    
    print("--- Step-by-Step Verification ---")
    # Sample 1 calculation: [1, 2, 3]
    # Neuron 1: 1*1 + 2*0 + 3*0 + bias(0) = 1
    # Neuron 2: 1*0 + 2*1 + 3*0 + bias(10) = 12
    # Neuron 3: 1*1 + 2*1 + 3*1 + bias(100) = 6 + 100 = 106
    # So Sample 1 Output should be: [1, 12, 106]
    
    # Sample 2 calculation: [4, 5, 6]
    # Neuron 1: 4*1 + ... = 4
    # Neuron 2: ... + 5*1 + ... + 10 = 15
    # Neuron 3: 4+5+6 + 100 = 115
    # So Sample 2 Output should be: [4, 15, 115]
    
    manual_calc = x @ layer.weight.T + layer.bias
    print(f"Manual Calculation (x @ W.T + b):\n{manual_calc}")

if __name__ == "__main__":
    explain_linear()
