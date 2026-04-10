import os
import gzip
import struct
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")   # 只保存图片，不弹窗
import matplotlib.pyplot as plt


# =========================================================
# 0. 路径与超参数设置
# =========================================================
MNIST_DIR = r"F:\Python_Project\ML_2026\data\MNIST\raw"   # 改成你的路径
RESULTS_DIR = os.path.join(os.getcwd(), "results_exp4_mnist_pca")

RANDOM_SEED = 42

TRAIN_SAMPLES = 12000
TEST_SAMPLES = 2000

# 给 MNIST 加噪声
NOISE_STD = 0.35

# 最终展示的 PCA 主成分个数
FINAL_N_COMPONENTS = 50

COMPONENT_CANDIDATES = [5, 10, 20, 30, 50, 80, 120, 200]


# =========================================================
# 1. 工具函数
# =========================================================
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def open_maybe_gz(base_path):
    """
    优先读未压缩文件，不存在就读 .gz
    """
    if os.path.exists(base_path):
        return open(base_path, "rb")
    gz_path = base_path + ".gz"
    if os.path.exists(gz_path):
        return gzip.open(gz_path, "rb")
    raise FileNotFoundError(f"找不到文件：{base_path} 或 {gz_path}")


def read_idx_images(file_base_path):
    """
    读取 MNIST 图像
    返回 shape = (N, 784)
    """
    with open_maybe_gz(file_base_path) as f:
        header = f.read(16)
        magic, num_images, rows, cols = struct.unpack(">IIII", header)

        if magic != 2051:
            raise ValueError(f"图像文件 magic number 错误，应为 2051，实际为 {magic}")

        data = np.frombuffer(f.read(), dtype=np.uint8)
        images = data.reshape(num_images, rows * cols).astype(np.float32)
    return images


def read_idx_labels(file_base_path):
    """
    读取 MNIST 标签
    返回 shape = (N,)
    """
    with open_maybe_gz(file_base_path) as f:
        header = f.read(8)
        magic, num_labels = struct.unpack(">II", header)

        if magic != 2049:
            raise ValueError(f"标签文件 magic number 错误，应为 2049，实际为 {magic}")

        labels = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    return labels


def balanced_subsample(X, y, total_samples, seed=42):
    """
    按类别均衡抽样，保证 0-9 每类都尽量均匀
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    n_classes = len(classes)

    per_class = total_samples // n_classes
    selected_idx = []

    for c in classes:
        idx_c = np.where(y == c)[0]
        choose = rng.choice(idx_c, size=per_class, replace=False)
        selected_idx.append(choose)

    selected_idx = np.concatenate(selected_idx)
    rng.shuffle(selected_idx)

    return X[selected_idx], y[selected_idx]


def add_gaussian_noise(X, noise_std=0.35, seed=42):
    """
    对 [0,1] 图像加高斯噪声，并裁剪回 [0,1]
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=X.shape).astype(np.float32)
    X_noisy = np.clip(X + noise, 0.0, 1.0)
    return X_noisy


def mse(A, B):
    return np.mean((A - B) ** 2)


def psnr(A, B, data_range=1.0):
    e = mse(A, B)
    if e < 1e-12:
        return float("inf")
    return 10.0 * np.log10((data_range ** 2) / e)


# =========================================================
# 2. PCA
# =========================================================
class ManualPCA:
    """
    手写 PCA：
    1) 仅做按像素均值中心化
    2) 计算协方差矩阵
    3) 用 np.linalg.eigh 做特征值分解
    4) 选前 n_components 个主成分
    """

    def __init__(self, n_components):
        self.n_components = n_components
        self.mean_ = None
        self.eigenvalues_ = None
        self.components_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        """
        X: (N, D)
        """
        n_samples, n_features = X.shape
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        # 协方差矩阵 shape=(D,D)，对 MNIST 即 784x784
        cov = (X_centered.T @ X_centered) / (n_samples - 1)

        # 协方差矩阵是实对称矩阵
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # 从大到小排序
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        self.eigenvalues_ = eigenvalues
        self.components_ = eigenvectors[:, :self.n_components]
        total_var = np.sum(eigenvalues)
        self.explained_variance_ratio_ = eigenvalues / total_var

        return self

    def transform(self, X):
        X_centered = X - self.mean_
        Z = X_centered @ self.components_
        return Z

    def inverse_transform(self, Z):
        X_recon = Z @ self.components_.T + self.mean_
        return np.clip(X_recon, 0.0, 1.0)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)


# =========================================================
# 3. 可视化函数
# =========================================================
def save_clean_noisy_denoised_examples(X_clean, X_noisy, X_denoised, y, save_path, num_show=10):
    plt.figure(figsize=(2 * num_show, 6))

    for i in range(num_show):
        # 第1行：干净图像
        plt.subplot(3, num_show, i + 1)
        plt.imshow(X_clean[i].reshape(28, 28), cmap="gray")
        plt.title(f"clean:{y[i]}")
        plt.axis("off")

        # 第2行：带噪图像
        plt.subplot(3, num_show, num_show + i + 1)
        plt.imshow(X_noisy[i].reshape(28, 28), cmap="gray")
        plt.title("noisy")
        plt.axis("off")

        # 第3行：去噪重建
        plt.subplot(3, num_show, 2 * num_show + i + 1)
        plt.imshow(X_denoised[i].reshape(28, 28), cmap="gray")
        plt.title("denoised")
        plt.axis("off")

    plt.suptitle("Clean / Noisy / PCA-Denoised Examples")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_reconstruction_by_k(X_clean, X_noisy, X_ref, pca_mean, save_path, component_list):
    """
    对同一批图像展示不同主成分数的重建效果
    X_ref: 用于重建的“参考数据”，通常是带噪图像
    """
    num_show = min(6, len(X_clean))
    rows = len(component_list) + 2

    plt.figure(figsize=(2 * num_show, 2 * rows))

    # 第一行：原图
    for i in range(num_show):
        plt.subplot(rows, num_show, i + 1)
        plt.imshow(X_clean[i].reshape(28, 28), cmap="gray")
        plt.title("clean")
        plt.axis("off")

    # 第二行：带噪
    for i in range(num_show):
        plt.subplot(rows, num_show, num_show + i + 1)
        plt.imshow(X_noisy[i].reshape(28, 28), cmap="gray")
        plt.title("noisy")
        plt.axis("off")

    # 不同 K 的重建
    for r, k in enumerate(component_list):
        pca = ManualPCA(n_components=k)
        pca.fit(pca_mean)   # pca_mean 实际传入的是 noisy train set
        Z = pca.transform(X_ref[:num_show])
        X_recon = pca.inverse_transform(Z)

        for i in range(num_show):
            plt.subplot(rows, num_show, (r + 2) * num_show + i + 1)
            plt.imshow(X_recon[i].reshape(28, 28), cmap="gray")
            plt.title(f"k={k}")
            plt.axis("off")

    plt.suptitle("Reconstruction under Different Numbers of Principal Components")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_explained_variance_plot(explained_ratio, save_path, topn=100):
    topn = min(topn, len(explained_ratio))
    x = np.arange(1, topn + 1)
    cum = np.cumsum(explained_ratio[:topn])

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.plot(x, explained_ratio[:topn], marker="o", markersize=2, linewidth=1)
    plt.xlabel("Principal Component Index")
    plt.ylabel("Explained Variance Ratio")
    plt.title("Explained Variance Ratio")

    plt.subplot(1, 2, 2)
    plt.plot(x, cum, marker="o", markersize=2, linewidth=1)
    plt.xlabel("Principal Component Index")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("Cumulative Explained Variance")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_top_components(components, save_path, num_show=16):
    plt.figure(figsize=(8, 8))
    num_show = min(num_show, components.shape[1])

    for i in range(num_show):
        plt.subplot(4, 4, i + 1)
        comp_img = components[:, i].reshape(28, 28)
        vmax = np.max(np.abs(comp_img))
        plt.imshow(comp_img, cmap="seismic", vmin=-vmax, vmax=vmax)
        plt.title(f"PC{i + 1}")
        plt.axis("off")

    plt.suptitle("Top Principal Components")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_metrics_vs_k_plot(k_list, mse_list, psnr_list, save_path):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(k_list, mse_list, marker="o")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Reconstruction MSE")
    plt.title("MSE vs Number of Components")

    plt.subplot(1, 2, 2)
    plt.plot(k_list, psnr_list, marker="o")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("PSNR")
    plt.title("PSNR vs Number of Components")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# =========================================================
# 4. 主程序
# =========================================================
def main():
    ensure_dir(RESULTS_DIR)
    rng = np.random.default_rng(RANDOM_SEED)

    print("========== Exp4: MNIST + 手写 PCA 去噪 ==========")
    print(f"MNIST_DIR   = {MNIST_DIR}")
    print(f"RESULTS_DIR = {RESULTS_DIR}")

    # -----------------------------------------------------
    # 1) 读取 MNIST
    # -----------------------------------------------------
    train_images_path = os.path.join(MNIST_DIR, "train-images-idx3-ubyte")
    train_labels_path = os.path.join(MNIST_DIR, "train-labels-idx1-ubyte")
    test_images_path = os.path.join(MNIST_DIR, "t10k-images-idx3-ubyte")
    test_labels_path = os.path.join(MNIST_DIR, "t10k-labels-idx1-ubyte")

    print("\n[1] 读取 MNIST 原始 IDX 数据...")
    X_train_full = read_idx_images(train_images_path) / 255.0
    y_train_full = read_idx_labels(train_labels_path)
    X_test_full = read_idx_images(test_images_path) / 255.0
    y_test_full = read_idx_labels(test_labels_path)

    print(f"训练集原始尺寸: X={X_train_full.shape}, y={y_train_full.shape}")
    print(f"测试集原始尺寸: X={X_test_full.shape}, y={y_test_full.shape}")

    # -----------------------------------------------------
    # 2) 均衡抽样
    # -----------------------------------------------------
    print("\n[2] 按类别均衡抽样...")
    X_train_clean, y_train = balanced_subsample(X_train_full, y_train_full, TRAIN_SAMPLES, seed=RANDOM_SEED)
    X_test_clean, y_test = balanced_subsample(X_test_full, y_test_full, TEST_SAMPLES, seed=RANDOM_SEED + 1)

    print(f"抽样后训练集: X={X_train_clean.shape}, y={y_train.shape}")
    print(f"抽样后测试集: X={X_test_clean.shape}, y={y_test.shape}")

    # -----------------------------------------------------
    # 3) 加噪
    # -----------------------------------------------------
    print("\n[3] 给 MNIST 加高斯噪声...")
    X_train_noisy = add_gaussian_noise(X_train_clean, noise_std=NOISE_STD, seed=RANDOM_SEED)
    X_test_noisy = add_gaussian_noise(X_test_clean, noise_std=NOISE_STD, seed=RANDOM_SEED + 1)

    # -----------------------------------------------------
    # 4) PCA 拟合与重建
    # -----------------------------------------------------
    print("\n[4] 手写 PCA 拟合...")
    start_time = time.time()

    pca = ManualPCA(n_components=FINAL_N_COMPONENTS)
    pca.fit(X_train_noisy)

    Z_test = pca.transform(X_test_noisy)
    X_test_denoised = pca.inverse_transform(Z_test)

    elapsed = time.time() - start_time
    print(f"PCA 训练与重建完成，用时 {elapsed:.2f} 秒")

    # -----------------------------------------------------
    # 5) 评估：去噪前后与干净图像比较
    # -----------------------------------------------------
    print("\n[5] 评估去噪效果...")
    noisy_mse = mse(X_test_noisy, X_test_clean)
    denoised_mse = mse(X_test_denoised, X_test_clean)

    noisy_psnr = psnr(X_test_noisy, X_test_clean)
    denoised_psnr = psnr(X_test_denoised, X_test_clean)

    improve_mse = (noisy_mse - denoised_mse) / noisy_mse * 100.0
    improve_psnr = denoised_psnr - noisy_psnr
    cum_var = np.sum(pca.explained_variance_ratio_[:FINAL_N_COMPONENTS])

    print(f"Noisy   MSE  = {noisy_mse:.6f}")
    print(f"Denoise MSE  = {denoised_mse:.6f}")
    print(f"MSE 改善比例 = {improve_mse:.2f}%")
    print(f"Noisy   PSNR = {noisy_psnr:.4f} dB")
    print(f"Denoise PSNR = {denoised_psnr:.4f} dB")
    print(f"PSNR 提升    = {improve_psnr:.4f} dB")
    print(f"前 {FINAL_N_COMPONENTS} 个主成分累计方差贡献率 = {cum_var:.4f}")

    # -----------------------------------------------------
    # 6) 评估不同主成分个数
    # -----------------------------------------------------
    print("\n[6] 评估不同主成分个数下的去噪效果...")
    mse_list = []
    psnr_list = []

    for k in COMPONENT_CANDIDATES:
        pca_k = ManualPCA(n_components=k)
        pca_k.fit(X_train_noisy)
        Zk = pca_k.transform(X_test_noisy)
        Xk = pca_k.inverse_transform(Zk)

        mse_k = mse(Xk, X_test_clean)
        psnr_k = psnr(Xk, X_test_clean)

        mse_list.append(mse_k)
        psnr_list.append(psnr_k)

        print(f"k={k:>3d} | MSE={mse_k:.6f} | PSNR={psnr_k:.4f} dB")

    # -----------------------------------------------------
    # 7) 保存图片
    # -----------------------------------------------------
    print("\n[7] 保存图片到结果文件夹...")

    save_clean_noisy_denoised_examples(
        X_test_clean, X_test_noisy, X_test_denoised, y_test,
        os.path.join(RESULTS_DIR, "01_clean_noisy_denoised_examples.png"),
        num_show=10
    )

    save_reconstruction_by_k(
        X_test_clean, X_test_noisy, X_test_noisy, X_train_noisy,
        os.path.join(RESULTS_DIR, "02_reconstruction_by_components.png"),
        component_list=[10, 30, 50, 100]
    )

    save_explained_variance_plot(
        pca.explained_variance_ratio_,
        os.path.join(RESULTS_DIR, "03_explained_variance.png"),
        topn=100
    )

    save_top_components(
        pca.components_,
        os.path.join(RESULTS_DIR, "04_top_principal_components.png"),
        num_show=16
    )

    save_metrics_vs_k_plot(
        COMPONENT_CANDIDATES,
        mse_list,
        psnr_list,
        os.path.join(RESULTS_DIR, "05_metrics_vs_components.png")
    )

    # -----------------------------------------------------
    # 8) 保存文字结果
    # -----------------------------------------------------
    metrics_path = os.path.join(RESULTS_DIR, "metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("Exp4: MNIST + 手写 PCA 去噪\n")
        f.write("=" * 60 + "\n")
        f.write(f"MNIST_DIR            = {MNIST_DIR}\n")
        f.write(f"RESULTS_DIR          = {RESULTS_DIR}\n\n")

        f.write("实验设置\n")
        f.write("-" * 30 + "\n")
        f.write(f"TRAIN_SAMPLES        = {TRAIN_SAMPLES}\n")
        f.write(f"TEST_SAMPLES         = {TEST_SAMPLES}\n")
        f.write(f"NOISE_STD            = {NOISE_STD}\n")
        f.write(f"FINAL_N_COMPONENTS   = {FINAL_N_COMPONENTS}\n")
        f.write(f"RANDOM_SEED          = {RANDOM_SEED}\n\n")

        f.write("总体去噪结果\n")
        f.write("-" * 30 + "\n")
        f.write(f"Noisy MSE            = {noisy_mse:.6f}\n")
        f.write(f"Denoised MSE         = {denoised_mse:.6f}\n")
        f.write(f"MSE Improvement      = {improve_mse:.2f}%\n")
        f.write(f"Noisy PSNR           = {noisy_psnr:.4f} dB\n")
        f.write(f"Denoised PSNR        = {denoised_psnr:.4f} dB\n")
        f.write(f"PSNR Gain            = {improve_psnr:.4f} dB\n")
        f.write(f"Cumulative Variance  = {cum_var:.6f}\n\n")

        f.write("不同主成分个数下的结果\n")
        f.write("-" * 30 + "\n")
        for k, m, p in zip(COMPONENT_CANDIDATES, mse_list, psnr_list):
            f.write(f"k={k:>3d} | MSE={m:.6f} | PSNR={p:.4f} dB\n")

    print(f"文字结果已保存：{metrics_path}")

    print("\n[完成]")
    print("生成文件：")
    print("  01_clean_noisy_denoised_examples.png")
    print("  02_reconstruction_by_components.png")
    print("  03_explained_variance.png")
    print("  04_top_principal_components.png")
    print("  05_metrics_vs_components.png")
    print("  metrics.txt")
    print(f"\n全部保存在：{RESULTS_DIR}")


if __name__ == "__main__":
    main()