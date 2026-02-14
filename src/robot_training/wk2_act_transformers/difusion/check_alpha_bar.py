"""
检查 alpha_bar 曲线
验证 n_steps 和 beta schedule 是否合理
"""
import torch
import matplotlib.pyplot as plt
import os

def check_schedule(n_steps=100, beta_min=1e-4, beta_max=0.05):
    """检查给定参数下的 alpha_bar 曲线"""

    betas = torch.linspace(beta_min, beta_max, n_steps)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    print(f"=== Schedule 参数 ===")
    print(f"n_steps: {n_steps}")
    print(f"beta: {beta_min} → {beta_max}")
    print(f"")
    print(f"=== 关键值 ===")
    print(f"alpha_bar[0]  (t=0):   {alpha_bars[0]:.4f}  (应该 ≈ 1，保留原始信号)")
    print(f"alpha_bar[-1] (t=T):   {alpha_bars[-1]:.6f}  (应该 ≈ 0，纯噪声)")
    print(f"")

    # 判断是否合理
    if alpha_bars[-1] > 0.1:
        print("⚠️  警告: alpha_bar 末端太大，最终不是纯噪声！")
        print("   建议: 增加 n_steps 或 beta_max")
    elif alpha_bars[-1] < 0.001:
        print("✅ alpha_bar 末端接近 0，schedule 合理")
    else:
        print("✅ alpha_bar 末端较小，基本合理")

    return alpha_bars

def plot_comparison():
    """对比不同 n_steps 的效果"""

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 左图：不同 n_steps 对比
    ax1 = axes[0]
    for n_steps in [50, 100, 200, 500, 1000]:
        betas = torch.linspace(1e-4, 0.02, n_steps)  # 固定 beta_max
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        # 归一化 x 轴到 [0, 1] 方便对比
        x = torch.linspace(0, 1, n_steps)
        ax1.plot(x.numpy(), alpha_bars.numpy(), label=f'n_steps={n_steps}')

    ax1.set_xlabel('Normalized Time (t/T)')
    ax1.set_ylabel('α_bar (Signal Retention)')
    ax1.set_title('Effect of n_steps (fixed β_max=0.02)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 右图：你代码里的实际 schedule
    ax2 = axes[1]
    alpha_bars = check_schedule(n_steps=100, beta_max=0.05)
    ax2.plot(alpha_bars.numpy(), 'b-', linewidth=2)
    ax2.axhline(y=0.01, color='r', linestyle='--', label='Target (≈0)')
    ax2.set_xlabel('Time Step t')
    ax2.set_ylabel('α_bar (Signal Retention)')
    ax2.set_title('Your Schedule (n_steps=100, β_max=0.05)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存到当前目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(script_dir, 'alpha_bar_check.png')
    plt.savefig(save_path, dpi=150)
    print(f"\n图片已保存: {save_path}")
    plt.show()

def find_optimal_n_steps(target_alpha_bar=0.01, beta_max=0.05):
    """
    固定 beta_max=0.05，找到需要多少步才能让 alpha_bar[-1] < target
    """
    beta_min = 1e-4

    print("=" * 50)
    print(f"固定 beta_max={beta_max}，寻找最优 n_steps")
    print(f"目标: alpha_bar[-1] < {target_alpha_bar}")
    print("=" * 50)
    print()

    print(f"{'n_steps':<10} {'alpha_bar[-1]':<15} {'状态'}")
    print("-" * 40)

    results = []
    for n in [100, 120, 140, 160, 180, 200, 250, 300, 400, 500]:
        betas = torch.linspace(beta_min, beta_max, n)
        alphas = 1.0 - betas
        alpha_bar_final = torch.cumprod(alphas, dim=0)[-1].item()

        status = "✅" if alpha_bar_final < target_alpha_bar else "❌"
        results.append((n, alpha_bar_final, status))

        marker = " ← 推荐" if (alpha_bar_final < target_alpha_bar and
                              alpha_bar_final > target_alpha_bar / 10) else ""
        print(f"{n:<10} {alpha_bar_final:<15.6f} {status}{marker}")

    print()

    # 找到最小的满足条件的 n_steps
    for n, alpha, status in results:
        if alpha < target_alpha_bar:
            print("=" * 50)
            print("【推荐配置】")
            print("=" * 50)
            print(f"  n_steps = {n}, beta_max = {beta_max}")
            print(f"  → alpha_bar[-1] = {alpha:.6f}")
            print()
            print("在 minimal_diffusion.py 中修改:")
            print(f'  diff = DiffusionManager(n_steps={n}, ...)')
            return n, beta_max

    return None, None


if __name__ == "__main__":
    print("=" * 50)
    print("检查你的 Diffusion Schedule")
    print("=" * 50)
    print()

    # 固定 beta_max=0.05，找最优 n_steps
    best_n, best_beta = find_optimal_n_steps(target_alpha_bar=0.01, beta_max=0.05)
    print()

    # 可视化对比
    plot_comparison()
