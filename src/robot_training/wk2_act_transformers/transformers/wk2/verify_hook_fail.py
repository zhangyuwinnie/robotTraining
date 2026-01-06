import torch
import torch.nn as nn

# 1. Define a simple model
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 2)

    def forward(self, x):
        return self.linear(x)

# 2. Define a spy hook
def my_spy_hook(module, input, output):
    print("✅ HOOK TRIGGERED: I saw the data pass through!")

def main():
    model = SimpleModel()
    x = torch.randn(1, 10)

    # 3. Register the hook
    model.register_forward_hook(my_spy_hook)

    print("--- Attempt 1: Calling model(x) (The Right Way) ---")
    out1 = model(x)
    print("Attempt 1 finished.\n")

    print("--- Attempt 2: Calling model.forward(x) (The Wrong Way) ---")
    out2 = model.forward(x)
    print("Attempt 2 finished.")

if __name__ == "__main__":
    main()
