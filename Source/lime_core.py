"""LIME dạng bảng, tự cài đặt phần cốt lõi. Không phải mã nguồn tác giả."""
from dataclasses import dataclass
import numpy as np

# Experiment-specific hyperparameters, not defaults prescribed by KDD 2016.
STD_FLOOR = 0.15
NOISE_SCALE = 0.70
RIDGE_ALPHA = 0.02
BINARY_PROB_FLOOR = 0.05


def weighted_r2(target, prediction, weights):
    """Weighted R²; return None when weighted target variance is numerically zero."""
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (target.ndim != 1 or target.size == 0 or prediction.shape != target.shape
            or weights.shape != target.shape or not np.isfinite(target).all()
            or not np.isfinite(prediction).all() or not np.isfinite(weights).all()
            or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError('Invalid weighted R2 inputs')
    mean = np.average(target, weights=weights)
    sst = np.sum(weights * (target - mean) ** 2)
    sse = np.sum(weights * (target - prediction) ** 2)
    # Scale-aware threshold in variance units. Never label an undefined R² as 1.
    scale = max(1.0, float(np.max(np.abs(target))) ** 2)
    if sst <= np.finfo(float).eps * weights.sum() * scale:
        return None
    return float(1 - sse / sst)


@dataclass
class LocalExplanation:
    intercept: float
    coefficients: np.ndarray
    used_features: np.ndarray
    fidelity_r2: float | None
    prediction_black_box: float
    prediction_surrogate: float
    sample_size: int


def explain_tabular(predict_proba, x, background, *, class_idx=1,
                    num_samples=1400, kernel_width=1.8, top_k=3, seed=2026):
    """LIME: tạo nhiễu lân cận, đánh trọng số, tìm mô hình tuyến tính thưa.

    Mọi cột chỉ chứa 0/1 được lấy mẫu Bernoulli; các cột còn lại
    được nhiễu Gaussian. Chọn đặc trưng bằng Ridge + top-K, không phải K-LASSO. Hàm là biến thể LIME minh bạch, không tuyên bố
    tương đương 100% thư viện LIME của tác giả.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    background = np.asarray(background, dtype=float)
    if background.ndim != 2 or background.shape[1] != len(x):
        raise ValueError('background phải là ma trận (n, p), p trùng với x')
    if not (0 < top_k <= len(x)) or num_samples < 20 or kernel_width <= 0:
        raise ValueError('tham số top_k / num_samples / kernel_width không hợp lệ')
    rng = np.random.default_rng(seed)
    p = len(x)
    mu = background.mean(axis=0)
    std = np.maximum(background.std(axis=0), STD_FLOOR)
    samples = x + rng.normal(size=(num_samples, p)) * std * NOISE_SCALE
    binary_cols = [j for j in range(p) if set(np.unique(background[:, j])).issubset({0., 1.})]
    for j in binary_cols:
        prob = float(np.clip(mu[j], BINARY_PROB_FLOOR, 1 - BINARY_PROB_FLOOR))
        samples[:, j] = rng.binomial(1, prob, size=num_samples)
    samples[0, :] = x

    # Dùng độ lệch được chuẩn hóa theo độ phân tán huấn luyện.
    z = (samples - x) / std
    squared_d = np.sum(z * z, axis=1)
    w = np.exp(-squared_d / (kernel_width ** 2))
    f = np.asarray(predict_proba(samples), dtype=float)[:, class_idx]
    if f.shape != (num_samples,) or not np.all(np.isfinite(f)):
        raise ValueError('predict_proba phải trả ma trận xác suất hợp lệ')

    def fit_weighted(cols):
        design = np.column_stack((np.ones(num_samples), z[:, cols]))
        penalty = np.diag([0.] + [RIDGE_ALPHA] * len(cols))
        params = np.linalg.solve(design.T @ (w[:, None] * design) + penalty,
                                 design.T @ (w * f))
        y_hat = design @ params
        return params, y_hat

    all_params, _ = fit_weighted(np.arange(p))
    indices = np.argsort(-np.abs(all_params[1:]))[:top_k]
    final_params, pred = fit_weighted(indices)
    r2 = weighted_r2(f, pred, w)
    coefs = np.zeros(p)
    coefs[indices] = final_params[1:]
    return LocalExplanation(float(final_params[0]), coefs, indices,
                            r2, float(f[0]), float(final_params[0]), num_samples)
