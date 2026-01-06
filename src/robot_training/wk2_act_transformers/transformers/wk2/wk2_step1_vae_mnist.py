import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os

# ==========================================
# First Principles: VAE vs Autoencoder
# ==========================================
# 1. Standard Autoencoder (AE):
#    - Maps input x -> fixed point z.
#    - Problem: The latent space is not continuous. A point between two trained z-points
#      might decode to garbage.
#
# 2. Variational Autoencoder (VAE):
#    - Maps input x -> a DISTRIBUTION (mu, sigma) in latent space.
#    - We sample z ~ N(mu, sigma).
#    - We force this distribution to be close to N(0, 1) using KL Divergence.
#    - Result: A smooth, continuous latent space where we can walk around and generate valid data.

# ==========================================
# Hyperparameters
# ==========================================
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 10
LATENT_DIM = 2  # Using 2D to easily visualize if we wanted to
HIDDEN_DIM = 400
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"Using device: {DEVICE}")

    # 1. Data Loading (MNIST)
    # We flatten the images to 784 (28x28) for the MLP
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # Download MNIST to a usually safe location or local dir
    train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    print(len(train_dataset))
    labels = [train_dataset[i][1] for i in range(len(train_dataset))]
    print(labels[0:100])
    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 2. Model Initialization
    # Input dim: 784 (28*28)
    # Hidden dim: 400 (Arbitrary choice for compression)
    # Latent dim: 2 (Compressed representation)
    model = VAE(input_dim=784, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # 3. Training Loop
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch_idx, (x, _) in enumerate(train_loader):
            # print(x.shape)
            x = x.view(-1, 784).to(DEVICE) # Flatten: [batch, 1, 28, 28] -> [batch, 784]
            # print(x.shape)
            x_shape=x.shape

            # Forward pass
            x_recon, mu, logvar = model(x)

            # Compute Loss
            loss = loss_function(x_recon, x, mu, logvar)

            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss / len(train_loader.dataset):.4f}")

    # 4. Verification: Generative Capability
    # We sample a random point from standard normal distribution N(0, 1)
    # and see if the decoder can turn it into a digit.
    print("\nVerifying Generation from Latent Space...")
    model.eval()
    with torch.no_grad():
        # Sample z from N(0, 1)
        z_sample = torch.randn(1, LATENT_DIM).to(DEVICE)
        z_shape=z_sample.shape
        
        # Decode
        generated_image = model.decode(z_sample)
        generated_image = generated_image.view(28, 28).cpu()

        # Save the result
        plt.figure()
        plt.imshow(generated_image, cmap='gray')
        plt.title(f"Generated Digit from z={z_sample.cpu().numpy()}")
        plt.axis('off')
        output_file = '/Users/yu/Desktop/test/robotTraining/src/robot_training/wk2_act_transformers/transformers/wk2/vae_generated_digit.png'
        plt.savefig(output_file)
        print(f"Generated image saved to {output_file}")


# ==========================================
# VAE Model Definition
# ==========================================
class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(VAE, self).__init__()

        # Encoder: x -> hidden
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        
        # Latent Space Projections
        # We predict MEAN (mu) and LOG VARIANCE (logvar)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder: z -> hidden -> x_recon
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        h1 = F.relu(self.fc1(x))
        mu = self.fc_mu(h1)
        logvar = self.fc_logvar(h1)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        The Reparameterization Trick
        Goal: We need to sample z ~ N(mu, var), but sampling is not differentiable.
        Solution: Move randomness to an input variable eps.
        z = mu + std * eps
        
        Why logvar?
        Neural networks output real numbers (-inf, inf). Variance must be positive.
        We predict log(var) so:
            var = exp(logvar)
            std = exp(0.5 * logvar)  <-- sqrt(exp(x)) = exp(0.5x)
        """
        # 1. Calculate Standard Deviation (std)
        std = torch.exp(0.5 * logvar) 
        
        # 2. Sample noise (eps) from Standard Normal N(0, 1)
        eps = torch.randn_like(std)
        
        # 3. Scale and shift
        z = mu + eps * std
        return z

    def decode(self, z):
        h3 = F.relu(self.fc3(z))
        
        # Use Sigmoid because MNIST pixels are normalized to [0, 1]
        return torch.sigmoid(self.fc4(h3)) 

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar


def loss_function(recon_x, x, mu, logvar):
    """
    VAE Loss = Reconstruction Loss + KL Divergence
    """
    # 1. Reconstruction Loss (how much does output look like input?)
    # Sum over all pixels (reduction='sum')
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')

    # 2. KL Divergence (KLD)
    # Measures how different our learned distribution (mu, logvar) is from N(0, 1).
    # Formula (analytic solution for Gaussians):
    # KLD = -0.5 * Sum(1 + log(sigma^2) - mu^2 - sigma^2)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return BCE + KLD

if __name__ == "__main__":
    main()
