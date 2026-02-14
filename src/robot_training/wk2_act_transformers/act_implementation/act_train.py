import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
import sys

# Add project root to path if needed, though running with PYTHONPATH=. is preferred
# Assuming running from project root
try:
    from robot_training.wk2_act_transformers.act_implementation.min_act import ACT
    from robot_training.wk2_act_transformers.act_implementation.act_dataset import ACTDataset
except ImportError:
    # Fallback for running inside the folder
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from min_act import ACT
    from act_dataset import ACTDataset

def train_act():
    # Config
    BATCH_SIZE = 64
    LR = 1e-4
    EPOCHS = 50
    CHUNK_SIZE = 20
    HIDDEN_DIM = 256
    LATENT_DIM = 32
    KL_WEIGHT = 10
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {DEVICE}")
    
    # 1. Dataset
    dataset_path = "data/act_expert_data.npy"
    dataset = ACTDataset(dataset_path, chunk_size=CHUNK_SIZE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # 2. Model
    # Obs (3) -> Action (1)
    model = ACT(
        action_dim=1, 
        joint_dim=3, 
        hidden_dim=HIDDEN_DIM, 
        latent_dim=LATENT_DIM,
        n_heads=4,
        n_layers=2,
        chunk_size=CHUNK_SIZE
    ).to(DEVICE)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    
    losses = []
    
    print("Starting Training...")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        total_l1 = 0
        total_kl = 0
        
        for batch_idx, (qpos, actions, is_pad) in enumerate(dataloader):
            qpos = qpos.to(DEVICE)     # [B, 3]
            actions = actions.to(DEVICE) # [B, 20, 1]
            
            # Forward
            pred_actions, mu, logvar = model(qpos, actions)
            
            # Loss
            # We should mask loss for padded actions if needed, but here simple L1
            # model.compute_loss computes L1 on whole sequence
            loss, l1, kl = model.compute_loss(pred_actions, actions, mu, logvar)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_l1 += l1.item()
            total_kl += kl.item()
            
        avg_loss = total_loss / len(dataloader)
        avg_l1 = total_l1 / len(dataloader)
        avg_kl = total_kl / len(dataloader)
        losses.append(avg_loss)

        print(f"Epoch {epoch+1}/{EPOCHS}: Loss={avg_loss:.4f} (L1={avg_l1:.4f}, KL={avg_kl:.4f})")
            
    # Save Model
    save_path = "data/act_pendulum_model.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    
    # Save Stats for Inference
    stats = dataset.get_stats()
    torch.save(stats, "data/act_stats.pth")
    print("Stats saved.")
    
    # Plot Loss
    plt.figure()
    plt.plot(losses)
    plt.title("ACT Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig("data/training_loss.png")
    print("Loss plot saved to data/training_loss.png")

if __name__ == "__main__":
    train_act()
