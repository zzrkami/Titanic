import matplotlib.pyplot as plt

def plot_training_history(train_history, save_path="./training_curve.png"):
    epochs = len(train_history["train_loss"])
    x_axis = range(1, epochs + 1)

    # 创建 1行2列 子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 左图：损失曲线
    ax1.plot(x_axis, train_history["train_loss"], label="Train Loss")
    ax1.plot(x_axis, train_history["val_loss"], label="Val Loss")
    ax1.set_title("Loss Curve")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 右图：准确率曲线
    ax2.plot(x_axis, train_history["train_acc"], label="Train Acc")
    ax2.plot(x_axis, train_history["val_acc"], label="Val Acc")
    ax2.set_title("Accuracy Curve")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)

    # 自动调整布局并保存
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"训练曲线已保存至: {save_path}")