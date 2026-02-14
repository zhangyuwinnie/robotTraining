import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. 准备数据 (The Data)
# Karpathy Style: 先看数据。我们要拟合一个 2D 的 "S-Curve" 分布。
# 这就像机器人要学习的轨迹分布：非线性。
# ==========================================

def get_data(n_samples=1000):
    # 生成 "Double Moon" 数据 (手动实现类似 sklearn.make_moons)
    # 包含了两个交错的半圆，这是经典的多模态分布
    
    n1 = n_samples // 2
    n2 = n_samples - n1
    
    # Moon 1 (Upper)
    t1 = np.linspace(0, np.pi, n1)
    x1 = np.cos(t1)
    y1 = np.sin(t1)
    
    # Moon 2 (Lower)
    t2 = np.linspace(0, np.pi, n2)
    x2 = 1 - np.cos(t2)
    y2 = 1 - np.sin(t2) - 0.5
    
    x = np.concatenate([x1, x2])
    y = np.concatenate([y1, y2])
    
    # 加入随机噪音
    x += np.random.normal(0, 0.05, n_samples)
    y += np.random.normal(0, 0.05, n_samples)
    
    data = np.stack([x, y], axis=1)
    
    # 归一化到 [-1, 1] 之间
    data = data - data.mean(axis=0)
    data = data / np.abs(data).max()
    return torch.tensor(data, dtype=torch.float32)

# ==========================================
# 2. 扩散过程 (The Forward Process)
# 核心公式: q(x_t | x_0)
# 就是不断加噪音： x_t = sqrt(alpha_bar) * x_0 + sqrt(1 - alpha_bar) * epsilon
# ==========================================

class DiffusionManager:
    def __init__(self, n_steps=200, device='cpu'):
        self.n_steps = n_steps
        self.device = device

        # 简单的线性 beta schedule
        # beta_max=0.05, n_steps=200 -> alpha_bar[-1] ≈ 0.004
        self.betas = torch.linspace(1e-4, 0.05, n_steps).to(device)
        # alphas: 第 t 步 保留原始信号的比例
        self.alphas = 1. - self.betas
        # alpha_bar (cumulative product): 代表从第 0 步到第 t 步，原始信号还剩下多少。
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        print(f'n_steps: {n_steps}, alpha_bar[-1]: {self.alpha_bars[-1]:.6f}')

    def sample_forward(self, x0, t, noise=None):
        """
        Input: 
            x0: 原始数据 (Batch, 2)
            t: 时间步 (Batch,)
        Output:
            xt: 加噪后的数据
            noise: 添加的噪音 (我们要预测的目标!)
        """
        if noise is None:
            noise = torch.randn_like(x0)
            
        # 获取对应的 alpha_bar
        # 注意：t 是 batch indices，我们需要 reshape alpha_bar 以便广播
        alpha_bar = self.alpha_bars[t].view(-1, 1)
        
        # Reparameterization trick
        # x_t = mean + std * noise
        mean = torch.sqrt(alpha_bar) * x0
        std = torch.sqrt(1 - alpha_bar)
        
        xt = mean + std * noise
        return xt, noise

# ==========================================
# 3. 神经网络 (The Model)
# 任务：输入 x_t 和 t，预测噪音 epsilon。
# 这只是一个简单的 MLP (Multi-Layer Perceptron)。
# ==========================================

class NoisePredictor(nn.Module):
    def __init__(self, x_dim=2, time_dim=64, hidden_dim=256):
        super().__init__()

        # Time Embedding: 把简单的整数 t 变成向量
        # 类似于 Transformer 的 Positional Encoding
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # 输入是 x_t (2维) + time embedding (64维)
        self.input_dim = x_dim + time_dim

        # 更深更宽的网络
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, x_dim)  # 输出预测的噪音，维度和 x 一样
        )

    def forward(self, x, t):
        # t: (Batch, 1) -> (Batch, time_dim)
        t_emb = self.time_mlp(t.float())
        
        # Concat x and t
        # x: (Batch, 2)
        x_input = torch.cat([x, t_emb], dim=1)
        
        return self.net(x_input)

# ==========================================
# 4. 训练 (Training)
# ==========================================

def train():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Setup
    n_steps = 200
    data = get_data(2000).to(device)
    diff = DiffusionManager(n_steps=n_steps, device=device)
    model = NoisePredictor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    losses = []
    n_epochs = 5000  # 增加训练轮数
    batch_size = 256  # 增大 batch size

    print(f"Training for {n_epochs} epochs...")
    for epoch in range(n_epochs + 1):
        # 1. 随机采样一个 batch 的 x0
        batch_idx = torch.randint(0, len(data), (batch_size,))
        x0 = data[batch_idx]

        # 2. 随机采样时间步 t
        t = torch.randint(0, diff.n_steps, (batch_size,)).to(device)

        # 3. 加噪 (Forward)
        xt, noise_true = diff.sample_forward(x0, t)

        # 4. 预测噪音 (Predict)
        noise_pred = model(xt, t.view(-1, 1))

        # 5. Loss: MSE between predicted noise and true noise
        loss = nn.MSELoss()(noise_pred, noise_true)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch}/{n_epochs}, Loss: {loss.item():.4f}")
            losses.append(loss.item())

    return model, diff

# ==========================================
# 5. 采样 / 逆向过程 (Sampling / Reverse)
# 从纯噪音中"雕刻"出数据
# ==========================================

@torch.no_grad()
def sample(model, diff, n_samples=500):
    model.eval()
    device = diff.device
    
    # 1. 从纯高斯噪音开始
    xt = torch.randn(n_samples, 2).to(device)
    print("xt initial noise std:", xt.std().item())
    print("xt initial noise mean:", xt.mean().item())
    
    # 记录每一步，为了以后做动画
    trajectory = [xt.cpu().numpy()]
    
    # 2. 一步步去噪 (t 从 T-1 到 0)
    for i in reversed(range(diff.n_steps)):
        t = torch.full((n_samples, 1), i, device=device, dtype=torch.float32)
        
        # 预测噪音
        epsilon_theta = model(xt, t)
        
        # 核心采样公式 (DDPM)
        # x_{t-1} = 1/sqrt(alpha) * (x_t - (1-alpha)/sqrt(1-alpha_bar) * epsilon) + sigma * z
        
        alpha = diff.alphas[i]
        alpha_bar = diff.alpha_bars[i]
        beta = diff.betas[i]
        
        if i > 0:
            z = torch.randn_like(xt)
        else:
            z = 0 # 最后一步不加噪音
            
        sigma = torch.sqrt(beta)
        
        # 这一坨数学就是把预测的噪音从 xt 里面减掉，再稍微加点随机扰动
        xt = (1 / torch.sqrt(alpha)) * (xt - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * epsilon_theta) + sigma * z
        
        trajectory.append(xt.cpu().numpy())
        
    return trajectory

# Visualize Data
def visualize_data(script_dir):
    data = get_data(1000)
    plt.figure(figsize=(6, 6))
    plt.scatter(data[:, 0], data[:, 1], alpha=0.5, s=10, label='Data')
    plt.title("Ground Truth Data Distribution (S-Curve)")
    save_path = os.path.join(script_dir, 'data_visualization.png')
    plt.savefig(save_path)
    print(f"Saved data visualization to {save_path}")

def save_animation(trajectory, script_dir):
    import matplotlib.animation as animation
    print("Generating animation...")
    
    fig, ax = plt.subplots(figsize=(6, 6))
    scatter = ax.scatter([], [], alpha=0.5, s=10)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_title("Diffusion Process")
    
    def update(frame):
        # frame goes from 0 to len(trajectory)-1
        data = trajectory[frame]
        scatter.set_offsets(data)
        ax.set_title(f"Diffusion Step {len(trajectory) - 1 - frame}")
        return scatter,
    
    # Interval: time between frames in ms
    ani = animation.FuncAnimation(fig, update, frames=len(trajectory), interval=50, blit=True)
    
    save_path = os.path.join(script_dir, 'diffusion_process.gif')
    # Use PillowWriter for gif support without needing ffmpeg installed
    ani.save(save_path, writer='pillow', fps=20)
    print(f"Saved animation to {save_path}")

# Run it!
if __name__ == "__main__":
    import os
    # Get current script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 0. Visualize Data
    visualize_data(script_dir)

    model, diff = train()
    traj = sample(model, diff)
    
    # Visualize final result
    final_data = traj[-1]
    plt.figure(figsize=(6, 6))
    plt.scatter(final_data[:, 0], final_data[:, 1], alpha=0.5, s=10)
    plt.title("Generated 'S-Curve' from Noise")
    
    save_path = os.path.join(script_dir, 'diffusion_result.png')
    plt.savefig(save_path)
    print(f"Done! Saved result to {save_path}")

    # Visualize Animation
    save_animation(traj, script_dir)
