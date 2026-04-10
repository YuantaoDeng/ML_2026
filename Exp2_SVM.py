import os
import gzip
import struct
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")   # 只保存图片，不弹窗
import matplotlib.pyplot as plt


# =========================================================
# 0. 路径、模型开关与超参数
# =========================================================
MNIST_DIR = r"F:\Python_Project\ML_2026\data\MNIST\raw"
RESULTS_DIR = os.path.join(os.getcwd(), "results_exp2_mnist_svm")

TRAIN_PER_CLASS = 1000
TEST_PER_CLASS = 200

MULTICLASS = "ovr"         # "ovr" or "ovo"
KERNEL = "linear"          # "linear" or "rbf"
EPOCHS = 15
BATCH_SIZE = 256
LEARNING_RATE = 0.02
REG_LAMBDA = 1e-4
RBF_GAMMA = 5e-4
RBF_N_COMPONENTS = 512

ENABLE_RANDOM_SEARCH = True
RANDOM_SEARCH_ITERATIONS = 8
SEARCH_TRAIN_PER_CLASS = 300
VALID_RATIO = 0.2
SEARCH_MULTICLASS_CHOICES = ["ovr", "ovo"]
SEARCH_KERNEL_CHOICES = ["linear", "rbf"]

RANDOM_SEED = 42
NUM_CLASSES = 10

ENABLE_STRATEGY_COMPARISON = True
COMPARISON_STRATEGIES = ["ovr", "ovo"]
BALANCED_TRAIN_CLASS_COUNTS = [TRAIN_PER_CLASS] * NUM_CLASSES
BALANCED_TEST_CLASS_COUNTS = [TEST_PER_CLASS] * NUM_CLASSES
IMBALANCED_TRAIN_CLASS_COUNTS = [1800, 1600, 1400, 1200, 1000, 800, 700, 600, 500, 400]
IMBALANCED_TEST_CLASS_COUNTS = [360, 320, 280, 240, 200, 160, 140, 120, 100, 80]


# =========================================================
# 1. 工具函数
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
            raise ValueError(f"图像文件 magic number 错误，读到的是 {magic}，应为 2051")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        images = data.reshape(num_images, rows * cols).astype(np.float32)
    return images


def read_idx_labels(file_base_path):
    with open_maybe_gz(file_base_path) as f:
        header = f.read(8)
        magic, num_labels = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"标签文件 magic number 错误，读到的是 {magic}，应为 2049")
        labels = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    return labels


def stratified_subsample(X, y, per_class, seed=42):
    rng = np.random.default_rng(seed)
    indices = []
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]
        if len(idx_c) < per_class:
            raise ValueError(f"类别 {c} 样本不足：需要 {per_class}，实际只有 {len(idx_c)}")
        indices.append(rng.choice(idx_c, size=per_class, replace=False))
    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X[indices], y[indices]


def normalize_per_class_counts(per_class_counts, num_classes=NUM_CLASSES):
    if np.isscalar(per_class_counts):
        counts = np.full(num_classes, int(per_class_counts), dtype=np.int64)
    else:
        counts = np.asarray(per_class_counts, dtype=np.int64)
        if counts.shape != (num_classes,):
            raise ValueError(f"per_class_counts 长度必须为 {num_classes}，当前为 {counts.shape}")
    if np.any(counts <= 0):
        raise ValueError("每个类别的采样数都必须大于 0")
    return counts


def stratified_subsample_by_counts(X, y, per_class_counts, seed=42):
    counts = normalize_per_class_counts(per_class_counts, num_classes=len(np.unique(y)))
    rng = np.random.default_rng(seed)
    indices = []
    for idx, c in enumerate(np.unique(y)):
        idx_c = np.where(y == c)[0]
        need = int(counts[idx])
        if len(idx_c) < need:
            raise ValueError(f"类别 {c} 样本不足：需要 {need}，实际只有 {len(idx_c)}")
        indices.append(rng.choice(idx_c, size=need, replace=False))
    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X[indices], y[indices]


def stratified_train_val_split(X, y, val_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_ratio))
        n_val = max(1, min(n_val, len(idx) - 1))
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    train_idx = np.concatenate(train_idx)
    val_idx = np.concatenate(val_idx)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def standardize_train_test(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-8] = 1.0
    X_train_std = (X_train - mean) / std
    X_test_std = (X_test - mean) / std
    return X_train_std.astype(np.float32), X_test_std.astype(np.float32), mean, std


def train_test_summary(y):
    return ", ".join([f"class {c}: {np.sum(y == c)}" for c in range(NUM_CLASSES)])


def class_counts_summary(per_class_counts):
    counts = normalize_per_class_counts(per_class_counts)
    return ", ".join([f"class {c}: {counts[c]}" for c in range(NUM_CLASSES)])


def build_sampled_dataset(
    X_train_full,
    y_train_full,
    X_test_full,
    y_test_full,
    train_class_counts,
    test_class_counts,
    seed=42,
    name="balanced",
):
    train_counts = normalize_per_class_counts(train_class_counts)
    test_counts = normalize_per_class_counts(test_class_counts)
    X_train_raw, y_train = stratified_subsample_by_counts(
        X_train_full, y_train_full, train_counts, seed=seed
    )
    X_test_raw, y_test = stratified_subsample_by_counts(
        X_test_full, y_test_full, test_counts, seed=seed + 1
    )
    X_train_std, X_test_std, mean, std = standardize_train_test(X_train_raw, X_test_raw)
    return {
        "name": name,
        "train_counts": train_counts,
        "test_counts": test_counts,
        "X_train_raw": X_train_raw,
        "y_train": y_train,
        "X_test_raw": X_test_raw,
        "y_test": y_test,
        "X_train_std": X_train_std,
        "X_test_std": X_test_std,
        "mean": mean,
        "std": std,
    }


def log_uniform_sample(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def format_config(config):
    text = (
        f"multiclass={config['multiclass']}, kernel={config['kernel']}, "
        f"lr={config['lr']:.6g}, reg_lambda={config['reg_lambda']:.6g}, "
        f"epochs={config['epochs']}, batch_size={config['batch_size']}"
    )
    if config["kernel"] == "rbf":
        text += f", gamma={config['gamma']:.6g}, rbf_n_components={config['rbf_n_components']}"
    return text


# =========================================================
# 2. 特征映射：linear / rbf
# =========================================================
class IdentityFeatureMap:
    def __init__(self):
        self.input_dim_ = None
        self.output_dim_ = None

    def fit(self, X):
        self.input_dim_ = X.shape[1]
        self.output_dim_ = X.shape[1]
        return self

    def transform(self, X):
        return X.astype(np.float32, copy=False)


class RBFFeatureMap:
    def __init__(self, gamma=5e-4, n_components=512, random_state=42):
        self.gamma = gamma
        self.n_components = n_components
        self.random_state = random_state
        self.input_dim_ = None
        self.output_dim_ = n_components
        self.random_weights_ = None
        self.random_bias_ = None

    def fit(self, X):
        rng = np.random.default_rng(self.random_state)
        self.input_dim_ = X.shape[1]
        self.random_weights_ = rng.normal(
            0.0, np.sqrt(2.0 * self.gamma), size=(self.input_dim_, self.n_components)
        ).astype(np.float32)
        self.random_bias_ = rng.uniform(0.0, 2.0 * np.pi, size=self.n_components).astype(np.float32)
        return self

    def transform(self, X):
        projection = X @ self.random_weights_ + self.random_bias_[None, :]
        return (np.sqrt(2.0 / self.n_components) * np.cos(projection)).astype(np.float32)


# =========================================================
# 3. 二分类线性 SVM（在特征空间中训练）
# =========================================================
class BinaryLinearSVM:
    def __init__(
        self, lr=0.02, reg_lambda=1e-4, epochs=15, batch_size=256, random_state=42, verbose=True
    ):
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose
        self.w = None
        self.b = 0.0
        self.loss_history = []

    def _objective(self, X, y):
        scores = X @ self.w + self.b
        margins = y * scores
        hinge = np.maximum(0.0, 1.0 - margins)
        return float(0.5 * self.reg_lambda * np.sum(self.w ** 2) + np.mean(hinge))

    def fit(self, X, y, task_name=None):
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        self.w = rng.normal(0, 0.01, size=n_features).astype(np.float32)
        self.b = 0.0
        self.loss_history = []
        batch_size = min(self.batch_size, n_samples)
        prefix = f"    [{task_name}] " if task_name else "    "

        for epoch in range(self.epochs):
            perm = rng.permutation(n_samples)
            X_shuf, y_shuf = X[perm], y[perm].astype(np.float32, copy=False)
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                xb, yb = X_shuf[start:end], y_shuf[start:end]
                scores = xb @ self.w + self.b
                margins = yb * scores
                active = margins < 1.0
                if np.any(active):
                    grad_w = self.reg_lambda * self.w - np.mean(yb[active, None] * xb[active], axis=0)
                    grad_b = -float(np.mean(yb[active]))
                else:
                    grad_w = self.reg_lambda * self.w
                    grad_b = 0.0
                self.w -= self.lr * grad_w
                self.b -= self.lr * grad_b
            loss = self._objective(X, y)
            self.loss_history.append(loss)
            if self.verbose:
                print(f"{prefix}epoch {epoch + 1:02d}/{self.epochs} | loss = {loss:.6f}")
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


# =========================================================
# 4. 支持 OVR / OVO 与 linear / rbf 的多分类 SVM
# =========================================================
class MultiClassSVM:
    def __init__(
        self,
        multiclass="ovr",
        kernel="linear",
        lr=0.02,
        reg_lambda=1e-4,
        epochs=15,
        batch_size=256,
        gamma=5e-4,
        rbf_n_components=512,
        random_state=42,
        verbose=True,
    ):
        self.multiclass = multiclass.lower()
        self.kernel = kernel.lower()
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.epochs = epochs
        self.batch_size = batch_size
        self.gamma = gamma
        self.rbf_n_components = rbf_n_components
        self.random_state = random_state
        self.verbose = verbose

        if self.multiclass not in {"ovr", "ovo"}:
            raise ValueError("multiclass 只能是 'ovr' 或 'ovo'")
        if self.kernel not in {"linear", "rbf"}:
            raise ValueError("kernel 只能是 'linear' 或 'rbf'")

        self.classes_ = None
        self.feature_map_ = None
        self.models_ = []
        self.task_names_ = []
        self.task_pairs_ = []
        self.W_ = None
        self.b_ = None

    def _build_feature_map(self):
        if self.kernel == "linear":
            return IdentityFeatureMap()
        return RBFFeatureMap(self.gamma, self.rbf_n_components, self.random_state)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.feature_map_ = self._build_feature_map()
        self.feature_map_.fit(X)
        Z = self.feature_map_.transform(X)
        self.models_, self.task_names_, self.task_pairs_ = [], [], []

        if self.multiclass == "ovr":
            for i, c in enumerate(self.classes_):
                name = f"class {c} vs rest"
                if self.verbose:
                    print(f"\n[Training classifier: {name}]")
                y_bin = np.where(y == c, 1.0, -1.0).astype(np.float32)
                model = BinaryLinearSVM(
                    self.lr, self.reg_lambda, self.epochs, self.batch_size,
                    self.random_state + i, self.verbose
                )
                model.fit(Z, y_bin, task_name=name if self.verbose else None)
                self.models_.append(model)
                self.task_names_.append(name)
        else:
            pair_id = 0
            for i in range(len(self.classes_)):
                for j in range(i + 1, len(self.classes_)):
                    ci, cj = self.classes_[i], self.classes_[j]
                    name = f"class {ci} vs class {cj}"
                    if self.verbose:
                        print(f"\n[Training classifier: {name}]")
                    mask = (y == ci) | (y == cj)
                    Z_pair = Z[mask]
                    y_pair = np.where(y[mask] == ci, 1.0, -1.0).astype(np.float32)
                    model = BinaryLinearSVM(
                        self.lr, self.reg_lambda, self.epochs, self.batch_size,
                        self.random_state + pair_id, self.verbose
                    )
                    model.fit(Z_pair, y_pair, task_name=name if self.verbose else None)
                    self.models_.append(model)
                    self.task_names_.append(name)
                    self.task_pairs_.append((i, j))
                    pair_id += 1

        self.W_ = np.vstack([m.w for m in self.models_]).astype(np.float32)
        self.b_ = np.array([m.b for m in self.models_], dtype=np.float32)
        return self

    def _transform(self, X):
        return self.feature_map_.transform(X)

    def decision_function(self, X):
        Z = self._transform(X)
        if self.multiclass == "ovr":
            return Z @ self.W_.T + self.b_[None, :]

        n_samples, n_classes = Z.shape[0], len(self.classes_)
        votes = np.zeros((n_samples, n_classes), dtype=np.float32)
        margins = np.zeros((n_samples, n_classes), dtype=np.float32)
        for (i, j), model in zip(self.task_pairs_, self.models_):
            dec = model.decision_function(Z)
            pos = dec >= 0.0
            votes[pos, i] += 1.0
            votes[~pos, j] += 1.0
            margins[:, i] += dec
            margins[:, j] -= dec
        scale = np.max(np.abs(margins), axis=1, keepdims=True)
        scale[scale < 1e-8] = 1.0
        return votes + 1e-3 * (margins / scale)

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def get_class_templates(self):
        if self.kernel != "linear":
            return None
        if self.multiclass == "ovr":
            return np.vstack([m.w for m in self.models_]).astype(np.float32)

        templates = np.zeros((len(self.classes_), self.feature_map_.output_dim_), dtype=np.float32)
        counts = np.zeros(len(self.classes_), dtype=np.int64)
        for (i, j), model in zip(self.task_pairs_, self.models_):
            templates[i] += model.w
            templates[j] -= model.w
            counts[i] += 1
            counts[j] += 1
        counts[counts == 0] = 1
        templates /= counts[:, None]
        return templates


def make_default_config():
    return {
        "multiclass": MULTICLASS,
        "kernel": KERNEL,
        "lr": LEARNING_RATE,
        "reg_lambda": REG_LAMBDA,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "gamma": RBF_GAMMA,
        "rbf_n_components": RBF_N_COMPONENTS,
    }


def sample_random_config(rng, multiclass_choices, kernel_choices):
    kernel = str(rng.choice(kernel_choices))
    config = {
        "multiclass": str(rng.choice(multiclass_choices)),
        "kernel": kernel,
        "lr": log_uniform_sample(rng, 5e-3, 5e-2),
        "reg_lambda": log_uniform_sample(rng, 5e-6, 5e-4),
        "epochs": int(rng.choice([8, 10, 12, 15, 18])),
        "batch_size": int(rng.choice([128, 256, 512])),
        "gamma": RBF_GAMMA,
        "rbf_n_components": RBF_N_COMPONENTS,
    }
    if kernel == "rbf":
        config["gamma"] = log_uniform_sample(rng, 1e-4, 3e-3)
        config["rbf_n_components"] = int(rng.choice([256, 384, 512, 768]))
    return config


def config_signature(config):
    return (
        config["multiclass"], config["kernel"], round(config["lr"], 8),
        round(config["reg_lambda"], 8), int(config["epochs"]), int(config["batch_size"]),
        round(config["gamma"], 8), int(config["rbf_n_components"])
    )


def build_model_from_config(config, random_state=42, verbose=True):
    return MultiClassSVM(
        multiclass=config["multiclass"],
        kernel=config["kernel"],
        lr=config["lr"],
        reg_lambda=config["reg_lambda"],
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        gamma=config["gamma"],
        rbf_n_components=config["rbf_n_components"],
        random_state=random_state,
        verbose=verbose,
    )


def random_search_svm(X_train, y_train, X_val, y_val, n_iter=8, seed=42, multiclass_choices=None, kernel_choices=None):
    multiclass_choices = multiclass_choices or ["ovr", "ovo"]
    kernel_choices = kernel_choices or ["linear", "rbf"]
    rng = np.random.default_rng(seed)
    tried, history = set(), []
    best_config, best_acc, best_f1 = None, -np.inf, -np.inf

    for trial in range(1, n_iter + 1):
        for _ in range(50):
            config = sample_random_config(rng, multiclass_choices, kernel_choices)
            sig = config_signature(config)
            if sig not in tried:
                tried.add(sig)
                break

        print(f"\n[Random Search] trial {trial:02d}/{n_iter:02d}")
        print("  " + format_config(config))
        model = build_model_from_config(config, random_state=seed + 1000 + trial, verbose=False)
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        y_val_pred = model.predict(X_val)
        cm = confusion_matrix_manual(y_val, y_val_pred, num_classes=10)
        acc, _, _, _, _, _, macro_f1 = classification_metrics_from_cm(cm)
        history.append({
            "trial": trial,
            "config": config,
            "val_accuracy": float(acc),
            "val_macro_f1": float(macro_f1),
            "train_time_sec": float(train_time),
        })
        print(f"  val_accuracy={acc:.6f} | val_macro_f1={macro_f1:.6f} | train_time={train_time:.2f}s")
        if (acc > best_acc) or (np.isclose(acc, best_acc) and macro_f1 > best_f1):
            best_config, best_acc, best_f1 = config.copy(), acc, macro_f1
            print("  -> current best")

    return best_config, history


# =========================================================
# 5. 评估函数
# =========================================================
def confusion_matrix_manual(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def classification_metrics_from_cm(cm):
    num_classes = cm.shape[0]
    total = np.sum(cm)
    acc = np.trace(cm) / total

    precision = np.zeros(num_classes, dtype=np.float64)
    recall = np.zeros(num_classes, dtype=np.float64)
    f1 = np.zeros(num_classes, dtype=np.float64)

    for c in range(num_classes):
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


def evaluate_predictions(y_true, y_pred, num_classes=NUM_CLASSES):
    cm = confusion_matrix_manual(y_true, y_pred, num_classes=num_classes)
    acc, precision, recall, f1, macro_precision, macro_recall, macro_f1 = classification_metrics_from_cm(cm)
    return {
        "y_pred": y_pred,
        "confusion_matrix": cm,
        "accuracy": float(acc),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
    }


def evaluate_model(model, X_test, y_test, num_classes=NUM_CLASSES):
    y_pred = model.predict(X_test)
    return evaluate_predictions(y_test, y_pred, num_classes=num_classes)


def run_strategy_comparison(datasets, base_config, strategies=None, seed=42):
    strategies = strategies or ["ovr", "ovo"]
    results = []

    for dataset_id, dataset in enumerate(datasets):
        print(f"\n[Strategy Comparison] condition = {dataset['name']}")
        print(f"  train distribution: {class_counts_summary(dataset['train_counts'])}")
        print(f"  test distribution : {class_counts_summary(dataset['test_counts'])}")

        for strategy_id, strategy in enumerate(strategies):
            config = base_config.copy()
            config["multiclass"] = strategy
            print(f"  -> {strategy.upper()} | {format_config(config)}")

            model = build_model_from_config(
                config,
                random_state=seed + 5000 + dataset_id * 100 + strategy_id,
                verbose=False,
            )
            start_time = time.time()
            model.fit(dataset["X_train_std"], dataset["y_train"])
            train_time = time.time() - start_time

            evaluation = evaluate_model(model, dataset["X_test_std"], dataset["y_test"])
            result = {
                "condition": dataset["name"],
                "multiclass": strategy,
                "config": config.copy(),
                "train_counts": dataset["train_counts"].copy(),
                "test_counts": dataset["test_counts"].copy(),
                "train_size": int(len(dataset["y_train"])),
                "test_size": int(len(dataset["y_test"])),
                "binary_models": int(len(model.models_)),
                "train_time_sec": float(train_time),
                **evaluation,
            }
            results.append(result)

            print(
                "     "
                f"accuracy={result['accuracy']:.6f} | "
                f"macro_f1={result['macro_f1']:.6f} | "
                f"macro_precision={result['macro_precision']:.6f} | "
                f"macro_recall={result['macro_recall']:.6f} | "
                f"train_time={result['train_time_sec']:.2f}s | "
                f"binary_models={result['binary_models']}"
            )

    return results


# =========================================================
# 6. 可视化并保存图片
# =========================================================
def save_text_figure(message, title, save_path):
    plt.figure(figsize=(8, 4))
    plt.axis("off")
    plt.title(title)
    plt.text(0.5, 0.5, message, ha="center", va="center", fontsize=12, wrap=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_loss_curves(model, save_path):
    plt.figure(figsize=(10, 6))
    use_legend = len(model.models_) <= 15
    for name, binary_model in zip(model.task_names_, model.models_):
        if use_legend:
            plt.plot(binary_model.loss_history, linewidth=1.4, label=name)
        else:
            plt.plot(binary_model.loss_history, linewidth=1.2, alpha=0.7)
    plt.xlabel("Epoch")
    plt.ylabel("Objective Value")
    plt.title(f"{model.multiclass.upper()} + {model.kernel.upper()} SVM Training Loss Curves")
    if use_legend:
        plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_confusion_matrix(cm, save_path):
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(np.arange(10), np.arange(10))
    plt.yticks(np.arange(10), np.arange(10))
    plt.colorbar()
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_weight_templates(model, save_path):
    templates = model.get_class_templates()
    if templates is None or templates.shape[1] != 784:
        save_text_figure(
            "当前配置没有可直接还原成 28x28 的线性像素权重模板。\n这通常发生在 kernel='rbf' 时。",
            "Class Templates Not Available",
            save_path
        )
        return
    plt.figure(figsize=(12, 5))
    for c in range(10):
        plt.subplot(2, 5, c + 1)
        w_img = templates[c].reshape(28, 28)
        vmax = max(np.max(np.abs(w_img)), 1.0)
        plt.imshow(w_img, cmap="seismic", vmin=-vmax, vmax=vmax)
        plt.title(f"class {c}")
        plt.axis("off")
    plt.suptitle(f"{model.multiclass.upper()} {model.kernel.upper()} SVM Class Templates")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_misclassified_examples(X_raw, y_true, y_pred, save_path, max_show=25):
    wrong_idx = np.where(y_true != y_pred)[0]
    n_show = min(len(wrong_idx), max_show)
    if n_show == 0:
        save_text_figure("测试集没有误分类样本。", "Misclassified Examples", save_path)
        return
    plt.figure(figsize=(10, 10))
    for i in range(n_show):
        idx = wrong_idx[i]
        plt.subplot(5, 5, i + 1)
        plt.imshow(X_raw[idx].reshape(28, 28), cmap="gray")
        plt.title(f"T:{y_true[idx]} P:{y_pred[idx]}", fontsize=9)
        plt.axis("off")
    plt.suptitle("Misclassified Test Examples")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_random_prediction_examples(X_raw, y_true, y_pred, save_path, max_show=25, seed=42):
    if len(y_true) == 0:
        save_text_figure("测试集为空，无法随机展示预测样本。", "Random Prediction Examples", save_path)
        return
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(y_true), size=min(max_show, len(y_true)), replace=False)
    plt.figure(figsize=(10, 10))
    for i, idx in enumerate(chosen):
        plt.subplot(5, 5, i + 1)
        plt.imshow(X_raw[idx].reshape(28, 28), cmap="gray")
        ok = "OK" if y_true[idx] == y_pred[idx] else "ERR"
        plt.title(f"T:{y_true[idx]} P:{y_pred[idx]} {ok}", fontsize=8)
        plt.axis("off")
    plt.suptitle("Random Test Predictions")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_low_margin_examples(model, X_std, X_raw, y_true, save_path, max_show=25):
    scores = model.decision_function(X_std)
    sorted_scores = np.sort(scores, axis=1)
    margins = sorted_scores[:, -1] - sorted_scores[:, -2]
    y_pred = model.predict(X_std)
    chosen = np.argsort(margins)[:min(max_show, len(margins))]
    plt.figure(figsize=(10, 10))
    for i, idx in enumerate(chosen):
        plt.subplot(5, 5, i + 1)
        plt.imshow(X_raw[idx].reshape(28, 28), cmap="gray")
        plt.title(f"T:{y_true[idx]} P:{y_pred[idx]}\nmargin={margins[idx]:.3f}", fontsize=8)
        plt.axis("off")
    plt.suptitle("Lowest-Margin Test Examples")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_random_search_history(history, save_path):
    if len(history) == 0:
        save_text_figure("本次运行未启用随机搜索。", "Random Search History", save_path)
        return
    trials = np.arange(1, len(history) + 1)
    val_acc = np.array([h["val_accuracy"] for h in history])
    val_f1 = np.array([h["val_macro_f1"] for h in history])
    best_so_far = np.maximum.accumulate(val_acc)
    plt.figure(figsize=(10, 5))
    plt.plot(trials, val_acc, marker="o", label="Validation Accuracy")
    plt.plot(trials, best_so_far, linestyle="--", label="Best-so-far Accuracy")
    plt.plot(trials, val_f1, marker="s", label="Validation Macro F1")
    for h in history:
        plt.text(h["trial"], h["val_accuracy"], f"{h['config']['multiclass']}/{h['config']['kernel']}",
                 fontsize=8, ha="left", va="bottom")
    plt.xlabel("Random Search Trial")
    plt.ylabel("Score")
    plt.title("Random Search Validation Scores")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_strategy_comparison_chart(results, save_path):
    if len(results) == 0:
        save_text_figure("本次运行未启用 OVR vs OVO 对比实验。", "Strategy Comparison", save_path)
        return

    labels = [f"{r['condition']}\n{r['multiclass'].upper()}" for r in results]
    colors = ["tab:blue" if r["multiclass"] == "ovr" else "tab:orange" for r in results]
    metrics = [
        ("accuracy", "Accuracy", (0.0, 1.0)),
        ("macro_f1", "Macro F1", (0.0, 1.0)),
        ("train_time_sec", "Train Time (s)", None),
    ]

    x = np.arange(len(results))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle("OVR vs OVO under Balanced and Imbalanced Data")

    for ax, (key, title, ylim) in zip(axes, metrics):
        values = np.array([r[key] for r in results], dtype=np.float64)
        bars = ax.bar(x, values, color=colors, alpha=0.9)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        if ylim is not None:
            ax.set_ylim(*ylim)
        offset = 0.01 if key != "train_time_sec" else max(0.02, 0.02 * np.max(values))
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + offset,
                f"{value:.3f}" if key != "train_time_sec" else f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_strategy_confusion_grid(results, save_path):
    if len(results) == 0:
        save_text_figure("本次运行未启用 OVR vs OVO 对比实验。", "Strategy Confusion Matrices", save_path)
        return

    n_results = len(results)
    ncols = 2
    nrows = int(np.ceil(n_results / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 5 * nrows))
    axes = np.array(axes, dtype=object).reshape(nrows, ncols)
    image = None

    for ax, result in zip(axes.flat, results):
        image = ax.imshow(result["confusion_matrix"], cmap="Blues")
        ax.set_title(
            f"{result['condition'].capitalize()} | {result['multiclass'].upper()}\n"
            f"Acc={result['accuracy']:.3f}, Macro F1={result['macro_f1']:.3f}"
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_xticks(np.arange(NUM_CLASSES))
        ax.set_yticks(np.arange(NUM_CLASSES))

    for ax in list(axes.flat)[n_results:]:
        ax.axis("off")

    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.88)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# =========================================================
# 7. 主程序
# =========================================================
def main():
    ensure_dir(RESULTS_DIR)

    print("========== Exp2: MNIST + 手写可切换 OVR/OVO 与 linear/RBF SVM ==========")
    print(f"MNIST_DIR   = {MNIST_DIR}")
    print(f"RESULTS_DIR = {RESULTS_DIR}")
    print(f"ENABLE_RANDOM_SEARCH = {ENABLE_RANDOM_SEARCH}")
    print(f"ENABLE_STRATEGY_COMPARISON = {ENABLE_STRATEGY_COMPARISON}")

    # -----------------------------------------------------
    # 1) 读取数据
    # -----------------------------------------------------
    train_images_path = os.path.join(MNIST_DIR, "train-images-idx3-ubyte")
    train_labels_path = os.path.join(MNIST_DIR, "train-labels-idx1-ubyte")
    test_images_path = os.path.join(MNIST_DIR, "t10k-images-idx3-ubyte")
    test_labels_path = os.path.join(MNIST_DIR, "t10k-labels-idx1-ubyte")

    print("\n[1] 读取 MNIST 原始 IDX 数据...")
    X_train_full = read_idx_images(train_images_path)
    y_train_full = read_idx_labels(train_labels_path)
    X_test_full = read_idx_images(test_images_path)
    y_test_full = read_idx_labels(test_labels_path)

    print(f"训练集原始尺寸: X={X_train_full.shape}, y={y_train_full.shape}")
    print(f"测试集原始尺寸: X={X_test_full.shape}, y={y_test_full.shape}")

    # 归一化到 [0, 1]
    X_train_full = X_train_full / 255.0
    X_test_full = X_test_full / 255.0

    # -----------------------------------------------------
    # 2) 抽样（为了运行效率）
    # -----------------------------------------------------
    print("\n[2] 构造主实验使用的均衡子集...")
    balanced_dataset = build_sampled_dataset(
        X_train_full,
        y_train_full,
        X_test_full,
        y_test_full,
        BALANCED_TRAIN_CLASS_COUNTS,
        BALANCED_TEST_CLASS_COUNTS,
        seed=RANDOM_SEED,
        name="balanced",
    )
    X_train_raw = balanced_dataset["X_train_raw"]
    y_train = balanced_dataset["y_train"]
    X_test_raw = balanced_dataset["X_test_raw"]
    y_test = balanced_dataset["y_test"]

    print(f"抽样后训练集: X={X_train_raw.shape}, y={y_train.shape}")
    print(f"抽样后测试集: X={X_test_raw.shape}, y={y_test.shape}")
    print("训练集类别分布:", train_test_summary(y_train))
    print("测试集类别分布:", train_test_summary(y_test))

    # -----------------------------------------------------
    # 3) 随机搜索：仅在训练集内部切验证集
    # -----------------------------------------------------
    search_history = []
    final_config = make_default_config()

    if ENABLE_RANDOM_SEARCH:
        print("\n[3] 随机搜索超参数...")
        search_per_class = min(SEARCH_TRAIN_PER_CLASS, int(np.min(balanced_dataset["train_counts"])))

        if search_per_class < TRAIN_PER_CLASS:
            X_search_raw, y_search = stratified_subsample(
                X_train_raw, y_train, search_per_class, seed=RANDOM_SEED + 2
            )
        else:
            X_search_raw, y_search = X_train_raw, y_train

        X_search_train_raw, y_search_train, X_search_val_raw, y_search_val = stratified_train_val_split(
            X_search_raw, y_search, val_ratio=VALID_RATIO, seed=RANDOM_SEED + 3
        )
        X_search_train_std, X_search_val_std, _, _ = standardize_train_test(
            X_search_train_raw, X_search_val_raw
        )

        print(f"搜索训练集: X={X_search_train_std.shape}, y={y_search_train.shape}")
        print(f"搜索验证集: X={X_search_val_std.shape}, y={y_search_val.shape}")
        print(f"搜索空间 multiclass = {SEARCH_MULTICLASS_CHOICES}")
        print(f"搜索空间 kernel     = {SEARCH_KERNEL_CHOICES}")

        final_config, search_history = random_search_svm(
            X_search_train_std,
            y_search_train,
            X_search_val_std,
            y_search_val,
            n_iter=RANDOM_SEARCH_ITERATIONS,
            seed=RANDOM_SEED,
            multiclass_choices=SEARCH_MULTICLASS_CHOICES,
            kernel_choices=SEARCH_KERNEL_CHOICES,
        )
        print("\n[Random Search] best config:")
        print("  " + format_config(final_config))
    else:
        print("\n[3] 跳过随机搜索，使用默认配置。")
        print("  " + format_config(final_config))

    # -----------------------------------------------------
    # 4) 标准化完整训练集与测试集
    # -----------------------------------------------------
    print("\n[4] 标准化完整训练集/测试集...")
    X_train_std = balanced_dataset["X_train_std"]
    X_test_std = balanced_dataset["X_test_std"]

    # -----------------------------------------------------
    # 5) 训练最终模型
    # -----------------------------------------------------
    print("\n[5] 训练最终模型...")
    print("  " + format_config(final_config))
    if final_config["kernel"] == "rbf":
        print("  note: rbf 通过随机傅里叶特征进行近似。")
    start_time = time.time()

    model = build_model_from_config(
        final_config,
        random_state=RANDOM_SEED,
        verbose=True,
    )
    model.fit(X_train_std, y_train)

    elapsed = time.time() - start_time
    print(f"\n最终模型训练完成，用时 {elapsed:.2f} 秒")

    # -----------------------------------------------------
    # 6) 预测与评估
    # -----------------------------------------------------
    print("\n[6] 测试集评估...")
    final_eval = evaluate_model(model, X_test_std, y_test, num_classes=NUM_CLASSES)
    y_pred = final_eval["y_pred"]
    cm = final_eval["confusion_matrix"]
    acc = final_eval["accuracy"]
    precision = final_eval["precision"]
    recall = final_eval["recall"]
    f1 = final_eval["f1"]
    macro_precision = final_eval["macro_precision"]
    macro_recall = final_eval["macro_recall"]
    macro_f1 = final_eval["macro_f1"]

    print(f"Accuracy        = {acc:.6f}")
    print(f"Macro Precision = {macro_precision:.6f}")
    print(f"Macro Recall    = {macro_recall:.6f}")
    print(f"Macro F1        = {macro_f1:.6f}")

    print("\nPer-class metrics:")
    for c in range(NUM_CLASSES):
        print(
            f"class {c}: "
            f"precision={precision[c]:.4f}, "
            f"recall={recall[c]:.4f}, "
            f"f1={f1[c]:.4f}"
        )

    # -----------------------------------------------------
    # 7) OVR vs OVO 在均衡/非均衡条件下的对比
    # -----------------------------------------------------
    strategy_comparison_results = []
    comparison_base_config = final_config.copy()

    if ENABLE_STRATEGY_COMPARISON:
        print("\n[7] 运行 OVR vs OVO 对比实验...")
        print("  fixed hyperparameters (only multiclass changes):")
        print("  " + format_config(comparison_base_config))

        imbalanced_dataset = build_sampled_dataset(
            X_train_full,
            y_train_full,
            X_test_full,
            y_test_full,
            IMBALANCED_TRAIN_CLASS_COUNTS,
            IMBALANCED_TEST_CLASS_COUNTS,
            seed=RANDOM_SEED + 20,
            name="imbalanced",
        )

        strategy_comparison_results = run_strategy_comparison(
            [balanced_dataset, imbalanced_dataset],
            comparison_base_config,
            strategies=COMPARISON_STRATEGIES,
            seed=RANDOM_SEED,
        )
    else:
        print("\n[7] 跳过 OVR vs OVO 对比实验。")

    # -----------------------------------------------------
    # 8) 保存结果图片
    # -----------------------------------------------------
    print("\n[8] 保存图片到结果文件夹...")

    save_loss_curves(
        model,
        os.path.join(RESULTS_DIR, "01_loss_curves.png")
    )

    save_confusion_matrix(
        cm,
        os.path.join(RESULTS_DIR, "02_confusion_matrix.png")
    )

    save_weight_templates(
        model,
        os.path.join(RESULTS_DIR, "03_weight_templates.png")
    )

    save_misclassified_examples(
        X_test_raw,
        y_test,
        y_pred,
        os.path.join(RESULTS_DIR, "04_misclassified_examples.png"),
        max_show=25
    )

    save_low_margin_examples(
        model,
        X_test_std,
        X_test_raw,
        y_test,
        os.path.join(RESULTS_DIR, "05_low_margin_examples.png"),
        max_show=25
    )

    save_random_prediction_examples(
        X_test_raw,
        y_test,
        y_pred,
        os.path.join(RESULTS_DIR, "06_random_prediction_examples.png"),
        max_show=25,
        seed=RANDOM_SEED
    )

    save_random_search_history(
        search_history,
        os.path.join(RESULTS_DIR, "07_random_search_history.png")
    )

    save_strategy_comparison_chart(
        strategy_comparison_results,
        os.path.join(RESULTS_DIR, "08_strategy_comparison_metrics.png")
    )

    save_strategy_confusion_grid(
        strategy_comparison_results,
        os.path.join(RESULTS_DIR, "09_strategy_confusion_matrices.png")
    )

    # -----------------------------------------------------
    # 9) 保存文字结果
    # -----------------------------------------------------
    print("\n[9] 保存文字结果...")
    metrics_path = os.path.join(RESULTS_DIR, "metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("Exp2: MNIST + handcrafted OVR/OVO linear/RBF SVM\n")
        f.write("=" * 72 + "\n")
        f.write(f"MNIST_DIR   = {MNIST_DIR}\n")
        f.write(f"RESULTS_DIR = {RESULTS_DIR}\n\n")

        f.write("Data Settings\n")
        f.write("-" * 30 + "\n")
        f.write(f"TRAIN_PER_CLASS = {TRAIN_PER_CLASS}\n")
        f.write(f"TEST_PER_CLASS  = {TEST_PER_CLASS}\n")
        f.write(f"RANDOM_SEED     = {RANDOM_SEED}\n")
        f.write(f"BALANCED_TRAIN_CLASS_COUNTS = {BALANCED_TRAIN_CLASS_COUNTS}\n")
        f.write(f"BALANCED_TEST_CLASS_COUNTS  = {BALANCED_TEST_CLASS_COUNTS}\n")
        f.write(f"ENABLE_STRATEGY_COMPARISON  = {ENABLE_STRATEGY_COMPARISON}\n")
        f.write(f"COMPARISON_STRATEGIES       = {COMPARISON_STRATEGIES}\n")
        f.write(f"IMBALANCED_TRAIN_CLASS_COUNTS = {IMBALANCED_TRAIN_CLASS_COUNTS}\n")
        f.write(f"IMBALANCED_TEST_CLASS_COUNTS  = {IMBALANCED_TEST_CLASS_COUNTS}\n\n")

        f.write("Default Config\n")
        f.write("-" * 30 + "\n")
        f.write(f"DEFAULT_MULTICLASS     = {MULTICLASS}\n")
        f.write(f"DEFAULT_KERNEL         = {KERNEL}\n")
        f.write(f"DEFAULT_EPOCHS         = {EPOCHS}\n")
        f.write(f"DEFAULT_BATCH_SIZE     = {BATCH_SIZE}\n")
        f.write(f"DEFAULT_LEARNING_RATE  = {LEARNING_RATE}\n")
        f.write(f"DEFAULT_REG_LAMBDA     = {REG_LAMBDA}\n")
        f.write(f"DEFAULT_RBF_GAMMA      = {RBF_GAMMA}\n")
        f.write(f"DEFAULT_RBF_COMPONENTS = {RBF_N_COMPONENTS}\n\n")

        f.write("Random Search Settings\n")
        f.write("-" * 30 + "\n")
        f.write(f"ENABLE_RANDOM_SEARCH      = {ENABLE_RANDOM_SEARCH}\n")
        f.write(f"RANDOM_SEARCH_ITERATIONS  = {RANDOM_SEARCH_ITERATIONS}\n")
        f.write(f"SEARCH_TRAIN_PER_CLASS    = {SEARCH_TRAIN_PER_CLASS}\n")
        f.write(f"VALID_RATIO               = {VALID_RATIO}\n")
        f.write(f"SEARCH_MULTICLASS_CHOICES = {SEARCH_MULTICLASS_CHOICES}\n")
        f.write(f"SEARCH_KERNEL_CHOICES     = {SEARCH_KERNEL_CHOICES}\n\n")

        f.write("Final Model Config\n")
        f.write("-" * 30 + "\n")
        f.write(f"{format_config(final_config)}\n")
        if final_config["kernel"] == "rbf":
            f.write("note: rbf uses random Fourier features.\n")
        f.write("\n")

        f.write("Main Balanced Dataset\n")
        f.write("-" * 30 + "\n")
        f.write(f"train distribution = {class_counts_summary(balanced_dataset['train_counts'])}\n")
        f.write(f"test distribution  = {class_counts_summary(balanced_dataset['test_counts'])}\n")
        f.write(f"X_train shape      = {X_train_std.shape}\n")
        f.write(f"X_test shape       = {X_test_std.shape}\n")
        f.write(f"train_time         = {elapsed:.2f} sec\n\n")

        f.write("Final Model Metrics\n")
        f.write("-" * 30 + "\n")
        f.write(f"Accuracy        = {acc:.6f}\n")
        f.write(f"Macro Precision = {macro_precision:.6f}\n")
        f.write(f"Macro Recall    = {macro_recall:.6f}\n")
        f.write(f"Macro F1        = {macro_f1:.6f}\n\n")

        f.write("Per-class Metrics\n")
        f.write("-" * 30 + "\n")
        for c in range(NUM_CLASSES):
            f.write(
                f"class {c}: "
                f"precision={precision[c]:.6f}, "
                f"recall={recall[c]:.6f}, "
                f"f1={f1[c]:.6f}\n"
            )

        f.write("\nConfusion Matrix\n")
        f.write("-" * 30 + "\n")
        f.write(np.array2string(cm, separator=", "))
        f.write("\n\n")

        f.write("Random Search History\n")
        f.write("-" * 30 + "\n")
        if len(search_history) == 0:
            f.write("Random search was not enabled in this run.\n")
        else:
            for entry in search_history:
                f.write(
                    f"trial {entry['trial']:02d}: "
                    f"{format_config(entry['config'])} | "
                    f"val_accuracy={entry['val_accuracy']:.6f} | "
                    f"val_macro_f1={entry['val_macro_f1']:.6f} | "
                    f"train_time={entry['train_time_sec']:.2f}s\n"
                )

        f.write("\nOVR vs OVO Comparison\n")
        f.write("-" * 30 + "\n")
        f.write("The comparison keeps the same hyperparameters and only switches multiclass.\n")
        f.write(f"comparison base config = {format_config(comparison_base_config)}\n\n")

        if len(strategy_comparison_results) == 0:
            f.write("Strategy comparison was not enabled in this run.\n")
        else:
            for condition in ["balanced", "imbalanced"]:
                condition_results = [
                    result for result in strategy_comparison_results
                    if result["condition"] == condition
                ]
                if len(condition_results) == 0:
                    continue

                sample_result = condition_results[0]
                best_result = max(
                    condition_results,
                    key=lambda item: (item["macro_f1"], item["accuracy"])
                )

                f.write(f"[{condition}]\n")
                f.write(f"train distribution = {class_counts_summary(sample_result['train_counts'])}\n")
                f.write(f"test distribution  = {class_counts_summary(sample_result['test_counts'])}\n")

                for result in condition_results:
                    f.write(
                        f"{result['multiclass'].upper()}: "
                        f"binary_models={result['binary_models']}, "
                        f"train_size={result['train_size']}, "
                        f"test_size={result['test_size']}, "
                        f"train_time={result['train_time_sec']:.2f}s, "
                        f"accuracy={result['accuracy']:.6f}, "
                        f"macro_precision={result['macro_precision']:.6f}, "
                        f"macro_recall={result['macro_recall']:.6f}, "
                        f"macro_f1={result['macro_f1']:.6f}\n"
                    )

                f.write(
                    f"best by macro_f1 = {best_result['multiclass'].upper()} "
                    f"(macro_f1={best_result['macro_f1']:.6f}, "
                    f"accuracy={best_result['accuracy']:.6f})\n\n"
                )

    print(f"文字结果已保存：{metrics_path}")

    print("\n[完成]")
    print("生成的文件包括：")
    print("  01_loss_curves.png")
    print("  02_confusion_matrix.png")
    print("  03_weight_templates.png")
    print("  04_misclassified_examples.png")
    print("  05_low_margin_examples.png")
    print("  06_random_prediction_examples.png")
    print("  07_random_search_history.png")
    print("  08_strategy_comparison_metrics.png")
    print("  09_strategy_confusion_matrices.png")
    print("  metrics.txt")
    print(f"\n全部保存在：{RESULTS_DIR}")


if __name__ == "__main__":
    main()
