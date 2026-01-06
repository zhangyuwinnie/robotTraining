import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # 1. Main Path (The "Convolution")
        # If stride=2, this cuts H,W in half.
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 2. Skip Connection (The "Shortcut")
        # If dimensions change (stride=2 or channels change), we need to adapt 'x' to match 'F(x)'
        # 1x1 Conv is used to change dimensions without changing spatial size (unless stride > 1)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        print(f"    Block Input: {x.shape}")
        
        # Path A: Convolution (F(x))
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        print(f"    Block Conv Path Output: {out.shape}")
        
        # Path B: Shortcut (x)
        identity = self.shortcut(x)
        print(f"    Block Shortcut Output: {identity.shape}")
        
        # Combine: F(x) + x
        # This is the "Residual Connection"
        out += identity
        out = self.relu(out)
        return out

class MinResNet(nn.Module):
    def __init__(self):
        super().__init__()
        print("Initializing MinResNet...")
        # Initial Stage: Reduce size quickly ("The Stem")
        # 3 -> 64 Channels, 224 -> 56 Size
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3), # 224 -> 112
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)      # 112 -> 56
        )
        
        # Stage 1: Keep dimensions (64 -> 64)
        self.layer1 = ResidualBlock(64, 64, stride=1)
        
        # Stage 2: Downsample & Deeper (64 -> 128)
        self.layer2 = ResidualBlock(64, 128, stride=2)
        
        # Stage 3: Downsample & Deeper (128 -> 256)
        self.layer3 = ResidualBlock(128, 256, stride=2)
        
        # Stage 4: Downsample & Deeper (256 -> 512)
        # This matches the final output of ResNet18 used in ACT
        self.layer4 = ResidualBlock(256, 512, stride=2)

    def forward(self, x):
        print(f"\n[0] Input Image: {x.shape}")
        
        # 1. Stem
        x = self.initial_conv(x)
        print(f"[1] After Initial Conv & MaxPool: {x.shape} (Note: 224->56 huge drop)")
        
        # 2. Layers
        print("\n--- Layer 1 (64 -> 64) ---")
        x = self.layer1(x)
        
        print("\n--- Layer 2 (64 -> 128, Stride 2) ---")
        x = self.layer2(x)
        
        print("\n--- Layer 3 (128 -> 256, Stride 2) ---")
        x = self.layer3(x)
        
        print("\n--- Layer 4 (256 -> 512, Stride 2) ---")
        x = self.layer4(x)
        
        print(f"\n[Final] Feature Map: {x.shape}")
        return x

if __name__ == "__main__":
    # Simulate an image: Batch=1, RGB=3, H=224, W=224
    img = torch.randn(1, 3, 224, 224)
    model = MinResNet()
    out = model(img)
    print(out.shape)
