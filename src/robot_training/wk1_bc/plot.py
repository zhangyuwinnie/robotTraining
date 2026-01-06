import numpy as np
import matplotlib.pyplot as plt

def visualize_loss():
    # 假设真实标签 y_true = 1
    # x 是模型的预测值 (从 0.01 到 1.0)
    # 我们避开 0，因为 log(0) 是无穷大
    x = np.linspace(0.01, 1.0, 100)
    
    # 1. 计算 MSE Loss: (1 - x)^2
    # 为了方便对比，通常会乘以 0.5，但在形状上没区别
    loss_mse = (1 - x)**2
    
    # 2. 计算 Cross Entropy Loss: -log(x)
    loss_ce = -np.log(x)
    
    # 绘图
    plt.figure(figsize=(10, 6))
    
    # 画 MSE 曲线
    plt.plot(x, loss_mse, label='MSE Loss: (1-x)^2', color='blue', linewidth=2, linestyle='--')
    
    # 画 Cross Entropy 曲线
    plt.plot(x, loss_ce, label='Cross Entropy: -log(x)', color='red', linewidth=2)
    
    plt.title("MSE vs Cross Entropy (Target = 1)")
    plt.xlabel("Model Prediction (x)")
    plt.ylabel("Loss Value")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 标注关键区域
    plt.annotate('MSE Gradient is small\n(Weak feedback)', 
                 xy=(0.1, 0.9), xytext=(0.2, 1.5),
                 arrowprops=dict(facecolor='blue', shrink=0.05))
                 
    plt.annotate('CE Gradient is HUGE!\n(Strong feedback)', 
                 xy=(0.02, 3), xytext=(0.2, 4),
                 arrowprops=dict(facecolor='red', shrink=0.05))

    # 保存
    save_path = "loss_comparison.png"
    plt.savefig(save_path)
    print(f"Loss comparison plot saved to {save_path}")

if __name__ == "__main__":
    visualize_loss()