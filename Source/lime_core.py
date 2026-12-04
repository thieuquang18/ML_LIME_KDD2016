"""LIME dạng bảng, tự cài đặt phần cốt lõi. Không phải mã nguồn tác giả."""
from dataclasses import dataclass
import numpy as np


@dataclass
class LocalExplanation:
    intercept: float
    coefficients: np.ndarray
    used_features: np.ndarray
    fidelity_r2: float
    prediction_black_box: float
    prediction_surrogate: float
    sample_size: int


def explain_tabular(predict_proba, x, background, *, class_idx=1,
                    num_samples=1400, kernel_width=1.8, top_k=3, seed=2026):
    """LIME: tạo nhiễu lân cận, đánh trọng số, tìm mô hình tuyến tính thưa.

    Giả sử cột cuối (nếu là nhị phân) được lấy mẫu Bernoulli; cột khác
    được nhiễu Gaussian. Hàm là biến thể LIME minh bạch, không tuyên bố
    tương đương 100% thư viện LIME của tác giả.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    background = np.asarray(background, dtype=float)
    if background.ndim != 2 or background.shape[1] != len(x):
        raise ValueError('background ph?i l? ma tr?n (n, p), p tr?ng v?i x')
    if not (0 < top_k <= len(x)) or num_samples < 20 or kernel_width <= 0:
        raise ValueError('tham s? top_k / num_samples / kernel_width kh?ng h?p l?')
    rng = np.random.default_rng(seed)
    p = len(x)
    mu = background.mean(axis=0)
    std = np.maximum(background.std(axis=0), .15)
    samples = x + rng.normal(size=(num_samples, p)) * std * .70
    binary_cols = [j for j in range(p) if set(np.unique(background[:, j])).issubset({0., 1.})]
    for j in binary_cols:
        prob = float(np.clip(mu[j], .05, .95))
        samples[:, j] = rng.binomial(1, prob, size=num_samples)
    samples[0, :] = x

    # Dùng độ lệch được chuẩn hóa theo độ phân tán huấn luyện.
    z = (samples - x) / std
    squared_d = np.sum(z * z, axis=1)
    w = np.exp(-squared_d / (kernel_width ** 2))
    f = np.asarray(predict_proba(samples), dtype=float)[:, class_idx]
    if f.shape != (num_samples,) or not np.all(np.isfinite(f)):
        raise ValueError('predict_proba ph?i tr? ma tr?n x?c su?t h?p l?')

    def fit_weighted(cols):
        design = np.column_stack((np.ones(num_samples), z[:, cols]))
        penalty = np.diag([0.] + [.02] * len(cols))
        params = np.linalg.solve(design.T @ (w[:, None] * design) + penalty,
                                 design.T @ (w * f))
        y_hat = design @ params
        return params, y_hat

    all_params, _ = fit_weighted(np.arange(p))
    indices = np.argsort(-np.abs(all_params[1:]))[:top_k]
    final_params, pred = fit_weighted(indices)
    y_mean = np.sum(w * f) / np.sum(w)
    sst = np.sum(w * (f - y_mean) ** 2)
    sse = np.sum(w * (f - pred) ** 2)
    r2 = 1 - sse / sst if sst > 1e-12 else 1.0
    coefs = np.zeros(p)
    coefs[indices] = final_params[1:]
    return LocalExplanation(float(final_params[0]), coefs, indices,
                            float(r2), float(f[0]), float(final_params[0]), num_samples)
