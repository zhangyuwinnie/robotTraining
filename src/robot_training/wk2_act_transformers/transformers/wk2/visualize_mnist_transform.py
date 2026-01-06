import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

def main():
    print("=== 1. Loading Raw Data (No Transform) ===")
    # Load dataset WITHOUT transform to see original PIL Image
    raw_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=None)
    
    # Get the first image and label
    raw_image, label = raw_dataset[0]
    
    print(f"Type: {type(raw_image)}")
    print(f"Size: {raw_image.size}")
    print(f"Mode: {raw_image.mode} (L means Greyscale, 0-255)")
    
    # Peek at some pixel values (center 5x5 crop)
    raw_pixels = np.array(raw_image)
    print("\n--- Raw Pixels (Center 5x5) [Values: 0-255] ---")
    center_y, center_x = 14, 14
    print(raw_pixels[center_y-2:center_y+3, center_x-2:center_x+3])

    # Save original
    raw_image.save("src/robot_training/wk2_act_transformers/transformers/wk2/mnist_original.png")
    print("\nSaved raw image to 'wk2/mnist_original.png'")

    print("\n" + "="*40 + "\n")

    print("=== 2. Applying Transform (Chain: Rotate -> Tensor) ===")
    # Define the transform (The "Pipeline")
    # We use Compose to chain multiple operations serially
    to_tensor_transform = transforms.Compose([
        transforms.RandomRotation(90),  # Step 1: Rotate drastically to see effect
        transforms.ToTensor()           # Step 2: Translate to Tensor
    ])

    # Apply it (Pipeline: raw_image -> Rotation -> ToTensor -> tensor_image)
    tensor_image = to_tensor_transform(raw_image)

    print(f"Type: {type(tensor_image)}")
    print(f"Shape: {tensor_image.shape} (Channels, Height, Width)")
    print(f"Data Type: {tensor_image.dtype}")

    # Peek at the SAME pixel values
    print("\n--- Tensor Values (Center 5x5) [Values: 0.0-1.0] ---")
    # Note: Tensor is (C, H, W), so we index [0, y, x]
    print(tensor_image[0, center_y-2:center_y+3, center_x-2:center_x+3])

    print("\n=== Summary ===")
    print("Transform converted Integers (0-255) -> Floats (0.0-1.0).")
    print("It also moved channels first: (H, W) -> (C, H, W).")

if __name__ == "__main__":
    main()
