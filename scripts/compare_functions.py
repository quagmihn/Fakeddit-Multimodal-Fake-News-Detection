from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent.parent
PLOT_DIR = BASE_DIR / "outputs" / "plots"


def plot_activation_comparison(save_path: Path) -> None:
    """So sánh giá trị và đạo hàm của các hàm kích hoạt phổ biến bằng PyTorch Autograd."""
    activations = {
        "GELU (Đang dùng)": nn.GELU(),
        "ReLU": nn.ReLU(),
        "LeakyReLU (0.1)": nn.LeakyReLU(0.1),
        "SiLU / Swish": nn.SiLU(),
        "Tanh": nn.Tanh(),
        "Sigmoid": nn.Sigmoid(),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for name, act_fn in activations.items():
        x = torch.linspace(-5, 5, 400, requires_grad=True)
        y = act_fn(x)
        y.sum().backward()
        dy = x.grad

        lw = 3.0 if "Đang dùng" in name else 1.7
        ls = "-" if "Đang dùng" in name else "--"

        axes[0].plot(x.detach().numpy(), y.detach().numpy(), label=name, linewidth=lw, linestyle=ls)
        axes[1].plot(x.detach().numpy(), dy.detach().numpy(), label=name, linewidth=lw, linestyle=ls)

    axes[0].set_title("So sánh giá trị các Hàm Kích Hoạt $f(x)$")
    axes[0].set_xlabel("Đầu vào $x$")
    axes[0].set_ylabel("$f(x)$")
    axes[0].axhline(0, color="gray", linewidth=0.8)
    axes[0].axvline(0, color="gray", linewidth=0.8)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("So sánh đạo hàm $f'(x)$ (Đánh giá Vanishing Gradient)")
    axes[1].set_xlabel("Đầu vào $x$")
    axes[1].set_ylabel("$f'(x)$")
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].axvline(0, color="gray", linewidth=0.8)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Đã lưu biểu đồ hàm kích hoạt tại: {save_path}")


def plot_loss_comparison(save_path: Path) -> None:
    """So sánh các hàm Loss theo xác suất dự đoán đúng p_t trong khoảng (0, 1]."""
    pt = np.linspace(0.01, 0.99, 400)

    ce_loss = -np.log(pt)
    focal_g2 = ((1.0 - pt) ** 2.0) * (-np.log(pt))
    focal_g5 = ((1.0 - pt) ** 5.0) * (-np.log(pt))
    eps = 0.1
    label_smooth_ce = -(1.0 - eps) * np.log(pt) - eps * np.log(1.0 - pt)
    mse_loss = (1.0 - pt) ** 2
    hinge_loss = np.maximum(0.0, 1.0 - (2.0 * pt - 1.0))

    losses = {
        "Focal Loss (gamma=2.0 - Đang dùng)": focal_g2,
        "Focal Loss (gamma=5.0)": focal_g5,
        "Cross-Entropy Loss": ce_loss,
        "Label Smoothing CE (eps=0.1)": label_smooth_ce,
        "MSE Loss": mse_loss,
        "Hinge Loss": hinge_loss,
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for name, vals in losses.items():
        lw = 3.0 if "Đang dùng" in name else 1.7
        ls = "-" if "Đang dùng" in name else "--"
        axes[0].plot(pt, vals, label=name, linewidth=lw, linestyle=ls)

        # Độ lớn đạo hàm số |dL/dp_t| để thấy lực phạt ở vùng mẫu dễ vs mẫu khó
        grad_mag = np.abs(np.gradient(vals, pt))
        axes[1].plot(pt, grad_mag, label=name, linewidth=lw, linestyle=ls)

    axes[0].set_title("So sánh giá trị các Hàm Loss theo xác suất lớp đúng $p_t$")
    axes[0].set_xlabel("Xác suất dự đoán đúng $p_t$ (0: Sai hoàn toàn, 1: Đúng hoàn toàn)")
    axes[0].set_ylabel("Giá trị Loss")
    axes[0].set_ylim(0, 5.0)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Độ lớn Gradient $|dL/dp_t|$ (Mức độ ưu tiên sửa lỗi)")
    axes[1].set_xlabel("Xác suất dự đoán đúng $p_t$")
    axes[1].set_ylabel("$|dL/dp_t|$")
    axes[1].set_ylim(0, 15.0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Đã lưu biểu đồ hàm loss tại: {save_path}")


if __name__ == "__main__":
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot_activation_comparison(PLOT_DIR / "activation_comparison.png")
    plot_loss_comparison(PLOT_DIR / "loss_comparison.png")
    plt.show()