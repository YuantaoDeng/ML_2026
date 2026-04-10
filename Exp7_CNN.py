import os
import gzip
import struct
import time
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


# =========================================================
# 0. 路径与超参数
# =========================================================
MNIST_DIR = r"F:\Python_Project\ML_2026\data\MNIST\raw"  
RESULTS_DIR = os.path.join(os.getcwd(), "results_exp7_mnist_cnn_manual")

RANDOM_SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 10


TRAIN_PER_CLASS = 4000
VAL_PER_CLASS = 800

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# 1. 基础工具函数：建目录、读 IDX
# =========================================================
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def open_maybe_gz(base_path):
    if os.path.exists(base_path):
        return open(base_path, "rb")
    gz_path = base_path + ".gz"
    if os.path.exists(gz_path):
        return gzip.open(gz_path, "rb")
    raise FileNotFoundError(f"找不到文件：{base_path} 或 {gz_path}")


def read_idx_images(file_base_path):
    with open_maybe_gz(file_base_path) as f:
        header = f.read(16)
        magic, num_images, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051:
            raise ValueError(f"图像文件 magic number 错误：{magic}，应为 2051")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        images = data.reshape(num_images, rows * cols).astype(np.float32)
    return images


def read_idx_labels(file_base_path):
    with open_maybe_gz(file_base_path) as f:
        header = f.read(8)
        magic, num_labels = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"标签文件 magic number 错误：{magic}，应为 2049")
        labels = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    return labels


# =========================================================
# 2. 数据处理：分训练/验证，one-hot
# =========================================================
def split_train_val_by_class(X, y, train_per_class=5000, val_per_class=1000, seed=42):
    rng = np.random.default_rng(seed)

    train_idx_all = []
    val_idx_all = []

    for c in range(10):
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)

        if len(idx_c) < train_per_class + val_per_class:
            raise ValueError(
                f"类别 {c} 样本不足，需要 {train_per_class + val_per_class}，实际只有 {len(idx_c)}"
            )

        train_idx_all.append(idx_c[:train_per_class])
        val_idx_all.append(idx_c[train_per_class:train_per_class + val_per_class])

    train_idx_all = np.concatenate(train_idx_all)
    val_idx_all = np.concatenate(val_idx_all)

    rng.shuffle(train_idx_all)
    rng.shuffle(val_idx_all)

    return X[train_idx_all], y[train_idx_all], X[val_idx_all], y[val_idx_all]


def to_one_hot(labels, num_classes=10):
    """
    labels: torch.LongTensor, shape=(N,)
    return: torch.FloatTensor, shape=(N, num_classes)
    """
    y = torch.zeros((labels.shape[0], num_classes), dtype=torch.float32, device=labels.device)
    y.scatter_(1, labels.unsqueeze(1), 1.0)
    return y


def count_by_class(y_np):
    out = []
    for c in range(10):
        out.append(f"class {c}: {np.sum(y_np == c)}")
    return ", ".join(out)


# =========================================================
# 3. CNN 模型
# =========================================================
class ManualCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # conv1: 1 -> 8, kernel=3, padding=1
        self.w1 = nn.Parameter(torch.empty(8, 1, 3, 3))
        self.b1 = nn.Parameter(torch.zeros(8))

        # conv2: 8 -> 16, kernel=3, padding=1
        self.w2 = nn.Parameter(torch.empty(16, 8, 3, 3))
        self.b2 = nn.Parameter(torch.zeros(16))

        # fc1: 16*7*7 -> 128
        self.w3 = nn.Parameter(torch.empty(128, 16 * 7 * 7))
        self.b3 = nn.Parameter(torch.zeros(128))

        # fc2: 128 -> 10
        self.w4 = nn.Parameter(torch.empty(10, 128))
        self.b4 = nn.Parameter(torch.zeros(10))

        self.dropout_p = 0.3
        self.reset_parameters()

    def reset_parameters(self):
        # 初始化
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w3, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w4, a=math.sqrt(5))

        # bias 按 fan_in 初始化范围
        for w, b in [(self.w1, self.b1), (self.w2, self.b2), (self.w3, self.b3), (self.w4, self.b4)]:
            fan_in = w.size(1)
            if w.dim() > 2:
                fan_in = w.size(1) * w.size(2) * w.size(3)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(b, -bound, bound)

    def forward(self, x, return_feature_maps=False):
        # x: [B,1,28,28]

        # conv1 + relu + pool
        z1 = F.conv2d(x, self.w1, self.b1, stride=1, padding=1)   # [B,8,28,28]
        a1 = F.relu(z1)
        p1 = F.max_pool2d(a1, kernel_size=2, stride=2)             # [B,8,14,14]

        # conv2 + relu + pool
        z2 = F.conv2d(p1, self.w2, self.b2, stride=1, padding=1)  # [B,16,14,14]
        a2 = F.relu(z2)
        p2 = F.max_pool2d(a2, kernel_size=2, stride=2)            # [B,16,7,7]

        # flatten
        flat = p2.view(p2.size(0), -1)

        # fc1 + relu + dropout
        h1 = F.linear(flat, self.w3, self.b3)
        h1 = F.relu(h1)
        h1 = F.dropout(h1, p=self.dropout_p, training=self.training)

        # fc2 -> logits
        logits = F.linear(h1, self.w4, self.b4)

        if return_feature_maps:
            return logits, a1
        return logits


# =========================================================
# 4. one-hot 交叉熵损失
# =========================================================
def manual_cross_entropy_with_onehot(logits, target_onehot):
    """
    logits: [B, C]
    target_onehot: [B, C]
    """
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    loss = -(target_onehot * log_probs).sum(dim=1).mean()
    return loss


# =========================================================
# 5. 评估指标（confusion matrix / precision / recall）
# =========================================================
def confusion_matrix_manual(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def metrics_from_confusion_matrix(cm):
    total = np.sum(cm)
    acc = np.trace(cm) / total

    precision = np.zeros(10, dtype=np.float64)
    recall = np.zeros(10, dtype=np.float64)
    f1 = np.zeros(10, dtype=np.float64)

    for c in range(10):
        tp = cm[c, c]
        fp = np.sum(cm[:, c]) - tp
        fn = np.sum(cm[c, :]) - tp

        precision[c] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall[c] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision[c] + recall[c] > 0:
            f1[c] = 2 * precision[c] * recall[c] / (precision[c] + recall[c])
        else:
            f1[c] = 0.0

    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)

    return acc, precision, recall, f1, macro_precision, macro_recall, macro_f1


# =========================================================
# 6. 训练与评估循环
# =========================================================
def run_one_epoch_train(model, loader, optimizer, device):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        target_onehot = to_one_hot(batch_y, num_classes=10)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = manual_cross_entropy_with_onehot(logits, target_onehot)
        loss.backward()
        optimizer.step()

        preds = torch.argmax(logits, dim=1)
        total_loss += loss.item() * batch_x.size(0)
        total_correct += (preds == batch_y).sum().item()
        total_count += batch_x.size(0)

    avg_loss = total_loss / total_count
    avg_acc = total_correct / total_count
    return avg_loss, avg_acc


@torch.no_grad()
def run_one_epoch_eval(model, loader, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    y_true_all = []
    y_pred_all = []

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        target_onehot = to_one_hot(batch_y, num_classes=10)

        logits = model(batch_x)
        loss = manual_cross_entropy_with_onehot(logits, target_onehot)

        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item() * batch_x.size(0)
        total_correct += (preds == batch_y).sum().item()
        total_count += batch_x.size(0)

        y_true_all.append(batch_y.cpu().numpy())
        y_pred_all.append(preds.cpu().numpy())

    avg_loss = total_loss / total_count
    avg_acc = total_correct / total_count

    y_true_all = np.concatenate(y_true_all)
    y_pred_all = np.concatenate(y_pred_all)

    return avg_loss, avg_acc, y_true_all, y_pred_all


# =========================================================
# 7. 可视化并保存图片
# =========================================================
def save_training_curves(history, save_path):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], marker="o", label="train loss")
    plt.plot(epochs, history["val_loss"], marker="o", label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train / Validation Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], marker="o", label="train acc")
    plt.plot(epochs, history["val_acc"], marker="o", label="val acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Train / Validation Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_confusion_matrix(cm, save_path):
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix (Test Set)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(np.arange(10), np.arange(10))
    plt.yticks(np.arange(10), np.arange(10))
    plt.colorbar()

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_prediction_examples(images, y_true, y_pred, save_path, num_show=25):
    plt.figure(figsize=(10, 10))
    n = min(num_show, len(images))
    for i in range(n):
        plt.subplot(5, 5, i + 1)
        plt.imshow(images[i, 0], cmap="gray")
        color = "green" if y_true[i] == y_pred[i] else "red"
        plt.title(f"T:{y_true[i]} P:{y_pred[i]}", color=color, fontsize=9)
        plt.axis("off")
    plt.suptitle("Prediction Examples")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


@torch.no_grad()
def save_feature_maps(model, sample_image_tensor, save_path):
    """
    可视化第一层卷积输出特征图
    sample_image_tensor: [1,1,28,28]
    """
    model.eval()
    _, fmap = model(sample_image_tensor.to(DEVICE), return_feature_maps=True)
    fmap = fmap[0].cpu().numpy()  # [8,28,28]

    plt.figure(figsize=(10, 5))
    plt.subplot(2, 5, 1)
    plt.imshow(sample_image_tensor[0, 0].cpu().numpy(), cmap="gray")
    plt.title("input")
    plt.axis("off")

    for i in range(8):
        plt.subplot(2, 5, i + 2)
        plt.imshow(fmap[i], cmap="gray")
        plt.title(f"fm{i+1}")
        plt.axis("off")

    plt.suptitle("Feature Maps of First Convolution Layer")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_first_layer_kernels(model, save_path):
    kernels = model.w1.detach().cpu().numpy()  # [8,1,3,3]

    plt.figure(figsize=(8, 4))
    for i in range(kernels.shape[0]):
        plt.subplot(2, 4, i + 1)
        k = kernels[i, 0]
        vmax = np.max(np.abs(k))
        plt.imshow(k, cmap="seismic", vmin=-vmax, vmax=vmax)
        plt.title(f"k{i+1}")
        plt.axis("off")

    plt.suptitle("First-layer Convolution Kernels")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# =========================================================
# 8. 主程序
# =========================================================
def main():
    ensure_dir(RESULTS_DIR)
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("========== Exp7: MNIST + 手写 CNN ==========")
    print(f"MNIST_DIR   = {MNIST_DIR}")
    print(f"RESULTS_DIR = {RESULTS_DIR}")
    print(f"DEVICE      = {DEVICE}")

    # -----------------------------------------------------
    # 1) 读取 MNIST 原始数据
    # -----------------------------------------------------
    train_images_path = os.path.join(MNIST_DIR, "train-images-idx3-ubyte")
    train_labels_path = os.path.join(MNIST_DIR, "train-labels-idx1-ubyte")
    test_images_path = os.path.join(MNIST_DIR, "t10k-images-idx3-ubyte")
    test_labels_path = os.path.join(MNIST_DIR, "t10k-labels-idx1-ubyte")

    print("\n[1] 读取 MNIST 原始 IDX 文件...")
    X_train_full = read_idx_images(train_images_path) / 255.0
    y_train_full = read_idx_labels(train_labels_path)
    X_test = read_idx_images(test_images_path) / 255.0
    y_test = read_idx_labels(test_labels_path)

    print(f"训练集原始尺寸: X={X_train_full.shape}, y={y_train_full.shape}")
    print(f"测试集原始尺寸: X={X_test.shape}, y={y_test.shape}")

    # -----------------------------------------------------
    # 2) 划分 train / val
    # -----------------------------------------------------
    print("\n[2] 按类别均衡划分 train / val ...")
    X_train, y_train, X_val, y_val = split_train_val_by_class(
        X_train_full, y_train_full,
        train_per_class=TRAIN_PER_CLASS,
        val_per_class=VAL_PER_CLASS,
        seed=RANDOM_SEED
    )

    print(f"train: X={X_train.shape}, y={y_train.shape}")
    print(f"val  : X={X_val.shape}, y={y_val.shape}")
    print(f"test : X={X_test.shape}, y={y_test.shape}")
    print("train class distribution:", count_by_class(y_train))
    print("val   class distribution:", count_by_class(y_val))
    print("test  class distribution:", count_by_class(y_test))

    # -----------------------------------------------------
    # 3) 转成 Tensor，形状改为 [N,1,28,28]
    # -----------------------------------------------------
    print("\n[3] 构建 DataLoader ...")
    X_train_t = torch.tensor(X_train.reshape(-1, 1, 28, 28), dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)

    X_val_t = torch.tensor(X_val.reshape(-1, 1, 28, 28), dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    X_test_t = torch.tensor(X_test.reshape(-1, 1, 28, 28), dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t),
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # -----------------------------------------------------
    # 4) 建模与训练
    # -----------------------------------------------------
    print("\n[4] 初始化模型并开始训练...")
    model = ManualCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    best_val_acc = -1.0
    best_state = None

    start_time = time.time()

    for epoch in range(EPOCHS):
        train_loss, train_acc = run_one_epoch_train(model, train_loader, optimizer, DEVICE)
        val_loss, val_acc, _, _ = run_one_epoch_eval(model, val_loader, DEVICE)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch [{epoch+1:02d}/{EPOCHS}] | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

    elapsed = time.time() - start_time
    print(f"\n训练完成，用时 {elapsed:.2f} 秒")

    # -----------------------------------------------------
    # 5) 加载最佳模型，在测试集评估
    # -----------------------------------------------------
    print("\n[5] 在测试集上评估最佳模型...")
    model.load_state_dict(best_state)

    test_loss, test_acc, y_true, y_pred = run_one_epoch_eval(model, test_loader, DEVICE)

    cm = confusion_matrix_manual(y_true, y_pred, num_classes=10)
    acc, precision, recall, f1, macro_precision, macro_recall, macro_f1 = metrics_from_confusion_matrix(cm)

    print(f"Test Loss        = {test_loss:.6f}")
    print(f"Test Accuracy    = {acc:.6f}")
    print(f"Macro Precision  = {macro_precision:.6f}")
    print(f"Macro Recall     = {macro_recall:.6f}")
    print(f"Macro F1         = {macro_f1:.6f}")

    print("\nPer-class metrics:")
    for c in range(10):
        print(
            f"class {c}: "
            f"precision={precision[c]:.4f}, "
            f"recall={recall[c]:.4f}, "
            f"f1={f1[c]:.4f}"
        )

    # -----------------------------------------------------
    # 6) 保存图片
    # -----------------------------------------------------
    print("\n[6] 保存结果图片...")
    save_training_curves(
        history,
        os.path.join(RESULTS_DIR, "01_training_curves.png")
    )

    save_confusion_matrix(
        cm,
        os.path.join(RESULTS_DIR, "02_confusion_matrix.png")
    )

    # 前 25 个测试样本的预测结果
    save_prediction_examples(
        X_test_t[:25].numpy(),
        y_test_t[:25].numpy(),
        y_pred[:25],
        os.path.join(RESULTS_DIR, "03_prediction_examples.png"),
        num_show=25
    )

    # 第一层卷积特征图
    sample_image = X_test_t[0:1]
    save_feature_maps(
        model,
        sample_image,
        os.path.join(RESULTS_DIR, "04_feature_maps.png")
    )

    # 第一层卷积核可视化
    save_first_layer_kernels(
        model,
        os.path.join(RESULTS_DIR, "05_first_layer_kernels.png")
    )

    # -----------------------------------------------------
    # 7) 保存模型与文字结果
    # -----------------------------------------------------
    model_path = os.path.join(RESULTS_DIR, "best_model_manual_cnn.pth")
    torch.save(model.state_dict(), model_path)

    metrics_path = os.path.join(RESULTS_DIR, "metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("Exp7: MNIST + 手写 CNN\n")
        f.write("=" * 60 + "\n")
        f.write(f"MNIST_DIR         = {MNIST_DIR}\n")
        f.write(f"RESULTS_DIR       = {RESULTS_DIR}\n")
        f.write(f"DEVICE            = {DEVICE}\n\n")

        f.write("超参数设置\n")
        f.write("-" * 30 + "\n")
        f.write(f"BATCH_SIZE        = {BATCH_SIZE}\n")
        f.write(f"LEARNING_RATE     = {LEARNING_RATE}\n")
        f.write(f"EPOCHS            = {EPOCHS}\n")
        f.write(f"TRAIN_PER_CLASS   = {TRAIN_PER_CLASS}\n")
        f.write(f"VAL_PER_CLASS     = {VAL_PER_CLASS}\n")
        f.write(f"RANDOM_SEED       = {RANDOM_SEED}\n\n")

        f.write("数据规模\n")
        f.write("-" * 30 + "\n")
        f.write(f"Train size        = {len(X_train_t)}\n")
        f.write(f"Val size          = {len(X_val_t)}\n")
        f.write(f"Test size         = {len(X_test_t)}\n\n")

        f.write("测试集总体结果\n")
        f.write("-" * 30 + "\n")
        f.write(f"Test Loss         = {test_loss:.6f}\n")
        f.write(f"Test Accuracy     = {acc:.6f}\n")
        f.write(f"Macro Precision   = {macro_precision:.6f}\n")
        f.write(f"Macro Recall      = {macro_recall:.6f}\n")
        f.write(f"Macro F1          = {macro_f1:.6f}\n\n")

        f.write("各类别指标\n")
        f.write("-" * 30 + "\n")
        for c in range(10):
            f.write(
                f"class {c}: "
                f"precision={precision[c]:.6f}, "
                f"recall={recall[c]:.6f}, "
                f"f1={f1[c]:.6f}\n"
            )

        f.write("\n混淆矩阵\n")
        f.write("-" * 30 + "\n")
        f.write(np.array2string(cm, separator=", "))
        f.write("\n")

    print(f"模型已保存: {model_path}")
    print(f"文字结果已保存: {metrics_path}")

    print("\n[完成]")
    print("生成文件：")
    print("  01_training_curves.png")
    print("  02_confusion_matrix.png")
    print("  03_prediction_examples.png")
    print("  04_feature_maps.png")
    print("  05_first_layer_kernels.png")
    print("  best_model_manual_cnn.pth")
    print("  metrics.txt")
    print(f"\n全部保存在：{RESULTS_DIR}")


if __name__ == "__main__":
    main()