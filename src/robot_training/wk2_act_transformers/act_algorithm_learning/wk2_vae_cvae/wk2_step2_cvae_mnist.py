
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import os

# ==========================================
# Week 2 Step 2: Conditional VAE (CVAE) on MNIST
# ==========================================
# Key Difference from VAE:
# 1. Conditioning: We feed the Label (y) into BOTH Encoder and Decoder.
# 2. Encoder: P(z|x, y) -> See x AND y, generate z.
# 3. Decoder: P(x|z, y) -> See z AND y, reconstruct x.
# ==========================================

BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 10
LATENT_DIM = 2
HIDDEN_DIM = 400
NUM_CLASSES = 10  # MNIST has digits 0-9
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_mnist_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    return train_loader

# ==========================================
# CVAE Model Definition
# ==========================================
class CVAE(nn.Module):
    def __init__(self):
        super(CVAE, self).__init__()
        
        # --- Encoder ---
        # Input: Image (784) + Label (10) = 794
        # We use One-Hot Encoding for the label, so it takes 10 dimensions.
        self.input_dim = 784 + NUM_CLASSES 
        self.fc1 = nn.Linear(self.input_dim, HIDDEN_DIM)
        self.fc_mu = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        self.fc_logvar = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        
        # --- Decoder ---
        # Input: Latent (2) + Label (10) = 12
        self.latent_input_dim = LATENT_DIM + NUM_CLASSES
        self.fc3 = nn.Linear(self.latent_input_dim, HIDDEN_DIM)
        self.fc4 = nn.Linear(HIDDEN_DIM, 784)

    def encode(self, x, y):
        # 1. Concatenate x and y
        # x: [batch, 784]
        # y: [batch, 10] (One-hot)
        inputs = torch.cat([x, y], dim=1) # [batch, 794]
        
        h1 = F.relu(self.fc1(inputs))
        mu = self.fc_mu(h1)
        logvar = self.fc_logvar(h1)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, y):
        # 1. Concatenate z and y
        # z: [batch, 2]
        # y: [batch, 10]
        inputs = torch.cat([z, y], dim=1) # [batch, 12]
        
        h3 = F.relu(self.fc3(inputs))
        return torch.sigmoid(self.fc4(h3))

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, y), mu, logvar

# Loss function is exactly the same as VAE
# Because we are theoretically optimizing the exact same objective (ELBO), just conditioned on y.
def loss_function(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD

def to_one_hot(labels, num_classes):
    # labels: [batch_size] (e.g., [5, 0, 9])
    # output: [batch_size, num_classes] (One-hot matrix)
    return F.one_hot(labels, num_classes=num_classes).float().to(DEVICE)

def train():
    train_loader = get_mnist_data()
    model = CVAE().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print(f"Start Training CVAE on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch_idx, (x, labels) in enumerate(train_loader):
            # Prepare Data
            x = x.view(-1, 784).to(DEVICE)
            y = to_one_hot(labels.to(DEVICE), NUM_CLASSES)
            
            # Forward
            recon_x, mu, logvar = model(x, y) # Pass y too!
            
            # Loss & Backprop
            loss = loss_function(recon_x, x, mu, logvar)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss / len(train_loader.dataset):.4f}")

    print("\nTraining Complete.")
    return model

def verify_generation(model):
    print("\n--- Verifying CVAE Control Capability ---")
    model.eval()
    
    # Goal: Generate digits 0 to 9 using a FIXED z
    # This proves that 'y' controls the shape, not just 'z'.
    
    # 1. Fix the style (z)
    # Let's say z=[0.5, 0.5] (A specific style)
    # z_fixed = torch.zeros(1, LATENT_DIM).to(DEVICE)
    z_fixed = torch.tensor([[0.5, 0.5]]).float().to(DEVICE)
    
    generated_images = []
    
    with torch.no_grad():
        for digit in range(10):
            # 2. Prepare the condition (y)
            label = torch.tensor([digit]).to(DEVICE)
            y = to_one_hot(label, NUM_CLASSES)
            
            # 3. Decode
            # Note: We reuse the SAME z_fixed, but change y.
            recon_img = model.decode(z_fixed, y)
            generated_images.append(recon_img.view(28, 28).cpu())

    # Visualization
    # Ensure directory exists for saving image
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_file = os.path.join(script_dir, 'cvae_generated_digits_0_5.png')
    
    fig, axes = plt.subplots(1, 10, figsize=(15, 2))
    for i, ax in enumerate(axes):
        ax.imshow(generated_images[i], cmap='gray')
        ax.axis('off')
        ax.set_title(f"Digit {i}")
    
    plt.suptitle(f"Fixed z=[0.5, 0.5], Varying Condition y")
    plt.savefig(output_file)
    print(f"Saved visualization to {output_file}")


if __name__ == "__main__":
    model = train()
    verify_generation(model)
