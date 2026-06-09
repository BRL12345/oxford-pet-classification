import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


# =========================
# 保存模型
# =========================
def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")

# =========================
# 加载模型
# =========================
def load_model(model, path, device):
    model.load_state_dict(torch.load(path,map_location=device))
    print(f"Model loaded from:{path}")
    return model

# =========================
# 设置随机种子
# =========================
def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# =========================
# 绘制loss曲线
# =========================
def plot_loss_curve(
        train_loss_list,
        val_loss_list,
        save_path
):

    plt.figure(figsize=(8,6))

    plt.plot(
        train_loss_list,
        label="Train Loss"
    )

    plt.plot(
        val_loss_list,
        label="Val Loss"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title("Loss Curve")

    plt.legend()

    plt.grid()

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()
    print(f"Loss curve saved to:{save_path}")

# =========================
# 绘制Accuracy曲线
# =========================
def plot_acc_curve(
        train_acc_list,
        val_acc_list,
        save_path
):

    plt.figure(figsize=(8,6))

    plt.plot(
        train_acc_list,
        label="Train Accuracy"
    )

    plt.plot(
        val_acc_list,
        label="Val Accuracy"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.title("Accuracy Curve")

    plt.legend()

    plt.grid()

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()
    print(f"Accuracy curve saved to:{save_path}")



# =========================
# 绘制混淆矩阵
# =========================
def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",          # 🔥更清晰
        xticklabels=classes,
        yticklabels=classes
    )

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")

    plt.tight_layout()        # 🔥防止标签被裁剪
    plt.savefig(save_path)
    plt.close()

    print(f"Confusion matrix saved to {save_path}")

    return cm


# =========================
# 每类准确率
# =========================
def compute_per_class_accuracy(cm, classes):
    acc_dict = {}

    for i, cls in enumerate(classes):
        total = cm[i].sum()

        if total == 0:
            acc = 0.0
        else:
            acc = cm[i, i] / total   # 🔥更规范写法

        acc_dict[cls] = acc

    return acc_dict


# =========================
# 打印每类准确率（🔥加分项）
# =========================
def print_per_class_accuracy(acc_dict):
    print("\nPer-class Accuracy:")
    for k, v in acc_dict.items():
        print(f"{k}: {v:.4f}")

# =========================
# 保存实验结果
# =========================
def save_results(
        output_dir,
        experiment_name,
        train_acc_list,
        val_acc_list,
        best_val_loss
):

    result_path = (
        f"{output_dir}/results.txt"
    )

    with open(
        result_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            f"Experiment: {experiment_name}\n"
        )

        f.write(
            f"Final Train Acc: "
            f"{train_acc_list[-1]:.4f}\n"
        )

        f.write(
            f"Final Val Acc: "
            f"{val_acc_list[-1]:.4f}\n"
        )

        f.write(
            f"Best Val Loss: "
            f"{best_val_loss:.4f}\n"
        )
    print(f"Results saved to:{result_path}")

