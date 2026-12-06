import argparse
import csv
import os
import time
from collections.abc import Iterable

import numpy as np

TASK_CHOICES = ("auto", "classification", "embedding")

CSV_FIELDNAMES = (
    "speedup",
    "mean_absolute_error",
    "max_absolute_error",
    "cosine_sim",
    "kl_divergence",
    "top1_matches",
    "top5_matches",
    "top10_matches",
    "type",
    "task",
    "rmse",
    "rel_l2_error",
    "sqnr_db",
    "pearson_r",
    "linear_cka",
    "pooled_cosine_sim",
    "pooled_sqnr_db",
    "pairwise_spearman",
    "pairwise_sim_mae",
    "nn_recall_1",
    "nn_recall_5",
    "nn_recall_10",
)


def _as_class_outputs(float_out: np.ndarray, quant_out: np.ndarray):
    """Reshape model outputs to (batch, num_classes), last axis = classes."""
    float_probs = float_out.reshape(-1, float_out.shape[-1])
    quant_probs = quant_out.reshape(-1, quant_out.shape[-1])
    assert (
        float_probs.shape == quant_probs.shape
    ), f"Output shape mismatch: float {float_out.shape} vs quant {quant_out.shape}"
    return float_probs, quant_probs


def _is_probability_distribution(arr: np.ndarray, atol: float = 1e-3) -> bool:
    """True when rows along the last axis already lie on the probability simplex."""
    return bool(
        np.all(arr >= -1e-5)
        and np.all(arr <= 1.0 + 1e-5)
        and np.allclose(np.sum(arr, axis=-1), 1.0, atol=atol)
    )


def _resolve_task_mode(
    task_arg: str,
    float_out: np.ndarray,
    sample_feed: dict[str, np.ndarray],
) -> tuple[str, bool]:
    """Return ``(task_mode, auto_detected)`` for the given output and feed."""
    if task_arg in ("classification", "embedding"):
        return task_arg, False
    if task_arg != "auto":
        raise ValueError(f"Unsupported task mode: {task_arg}")

    if float_out.ndim == 3:
        return "embedding", True

    has_text_inputs = (
        "input_ids" in sample_feed or "attention_mask" in sample_feed
    )
    if has_text_inputs and not _is_probability_distribution(float_out):
        return "embedding", True

    return "classification", True


def _extract_attention_mask(
    feed: dict[str, np.ndarray], out_shape: tuple[int, ...]
) -> np.ndarray | None:
    """Return a boolean ``(B, L)`` mask when applicable to a 3D output."""
    if len(out_shape) != 3 or "attention_mask" not in feed:
        return None
    mask = np.asarray(feed["attention_mask"])
    if mask.shape == out_shape[:2]:
        return mask > 0
    if mask.ndim == 1 and out_shape[0] == 1 and mask.shape[0] == out_shape[1]:
        return (mask > 0).reshape(1, out_shape[1])
    return None


def _valid_token_vectors(
    out: np.ndarray, attention_mask: np.ndarray | None = None
) -> np.ndarray:
    """Extract 2D row vectors for valid tokens (3D) or samples (2D/other)."""
    if out.ndim == 3:
        if attention_mask is not None:
            mask = np.asarray(attention_mask) > 0
            if mask.shape == out.shape[:2] and np.any(mask):
                return out[mask]
        return out.reshape(-1, out.shape[-1])
    if out.ndim == 2:
        return out
    if out.ndim == 1:
        return out.reshape(1, -1)
    return out.reshape(out.shape[0], -1)


def _pool_embeddings(
    out: np.ndarray, attention_mask: np.ndarray | None = None
) -> np.ndarray:
    """Return ``(B, H)`` float64 embeddings using attention-masked mean pooling."""
    x = out.astype(np.float64, copy=False)
    if x.ndim == 3:
        if attention_mask is not None:
            mask = (np.asarray(attention_mask) > 0).astype(np.float64)
            if mask.shape == x.shape[:2]:
                counts = np.sum(mask, axis=1, keepdims=True)
                masked_mean = np.sum(x * mask[:, :, None], axis=1) / np.maximum(
                    counts, 1.0
                )
                plain_mean = np.mean(x, axis=1)
                return np.where(counts > 0.0, masked_mean, plain_mean)
        return np.mean(x, axis=1)
    if x.ndim == 2:
        return x
    if x.ndim == 1:
        return x.reshape(1, -1)
    return x.reshape(x.shape[0], -1)


def _l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Safely L2-normalize rows without dividing by zero."""
    x = vectors.astype(np.float64, copy=False)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(norms > eps, x / np.maximum(norms, eps), 0.0)


def _rowwise_cosine_values(
    a: np.ndarray, b: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """Return per-row cosine similarity with zero-norm guards."""
    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)
    norm_a = np.linalg.norm(a64, axis=-1)
    norm_b = np.linalg.norm(b64, axis=-1)
    dots = np.sum(a64 * b64, axis=-1)
    both_valid = (norm_a > eps) & (norm_b > eps)
    both_zero = (norm_a <= eps) & (norm_b <= eps)
    denom = np.where(both_valid, norm_a * norm_b, 1.0)
    sims = np.where(both_valid, np.clip(dots / denom, -1.0, 1.0), 0.0)
    return np.where(both_zero, 1.0, sims)


def _rowwise_cosine_similarity(
    a: np.ndarray, b: np.ndarray, eps: float = 1e-12
) -> float:
    """Mean row-wise cosine similarity with zero-norm guards."""
    return float(np.mean(_rowwise_cosine_values(a, b, eps=eps)))


def _rowwise_pearson_values(
    a: np.ndarray, b: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """Return per-row Pearson correlation (mean-centered cosine similarity)."""
    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)
    a_centered = a64 - np.mean(a64, axis=-1, keepdims=True)
    b_centered = b64 - np.mean(b64, axis=-1, keepdims=True)
    norm_a = np.linalg.norm(a_centered, axis=-1)
    norm_b = np.linalg.norm(b_centered, axis=-1)
    dots = np.sum(a_centered * b_centered, axis=-1)
    both_valid = (norm_a > eps) & (norm_b > eps)
    both_const = (norm_a <= eps) & (norm_b <= eps)
    const_equal = np.all(np.abs(a64 - b64) <= eps, axis=-1)
    denom = np.where(both_valid, norm_a * norm_b, 1.0)
    corrs = np.where(both_valid, np.clip(dots / denom, -1.0, 1.0), 0.0)
    return np.where(both_const & const_equal, 1.0, corrs)


def _rowwise_pearson_r(
    a: np.ndarray, b: np.ndarray, eps: float = 1e-12
) -> float:
    """Mean row-wise Pearson correlation."""
    return float(np.mean(_rowwise_pearson_values(a, b, eps=eps)))


def _sqnr_db(
    signal_power: float, noise_power: float, eps: float = 1e-12
) -> float:
    """Global SQNR (dB) from accumulated signal and quantization noise power."""
    return float(10.0 * np.log10((signal_power + eps) / (noise_power + eps)))


def _rel_l2_error(
    signal_power: float, noise_power: float, eps: float = 1e-12
) -> float:
    """Global relative L2 error from accumulated signal and noise power."""
    return float(np.sqrt(noise_power) / (np.sqrt(signal_power) + eps))


def _linear_cka(
    x: np.ndarray, y: np.ndarray, eps: float = 1e-12
) -> float | None:
    """Linear Centered Kernel Alignment between (N, D) representation matrices."""
    x64 = x.astype(np.float64, copy=False)
    y64 = y.astype(np.float64, copy=False)
    if x64.ndim != 2 or y64.ndim != 2 or x64.shape != y64.shape:
        raise ValueError(
            f"Linear CKA expects matching 2D arrays, got {x64.shape} and {y64.shape}"
        )
    n_samples, n_features = x64.shape
    if n_samples < 2:
        return None

    xc = x64 - np.mean(x64, axis=0, keepdims=True)
    yc = y64 - np.mean(y64, axis=0, keepdims=True)

    if n_samples <= n_features:
        gx = xc @ xc.T
        gy = yc @ yc.T
        denom = float(np.linalg.norm(gx, "fro") * np.linalg.norm(gy, "fro"))
        if denom <= eps:
            return None
        num = float(np.sum(gx * gy))
    else:
        cross = yc.T @ xc
        xx = xc.T @ xc
        yy = yc.T @ yc
        denom = float(np.linalg.norm(xx, "fro") * np.linalg.norm(yy, "fro"))
        if denom <= eps:
            return None
        num = float(np.sum(cross * cross))

    return float(np.clip(num / denom, 0.0, 1.0))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks (handling ties) in pure NumPy."""
    x = np.asarray(values, dtype=np.float64).ravel()
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64)

    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)

    change = np.empty(n + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = sorted_x[1:] != sorted_x[:-1]
    run_starts = np.flatnonzero(change)

    for start, end in zip(run_starts[:-1], run_starts[1:]):
        avg_rank = 0.5 * (start + 1 + end)
        ranks[order[start:end]] = avg_rank
    return ranks


def _spearman_rank_corr(
    a: np.ndarray, b: np.ndarray, eps: float = 1e-12
) -> float | None:
    """Pure-NumPy Spearman rank correlation with average-tie ranking."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        return None

    rx = _average_ranks(x)
    ry = _average_ranks(y)
    rx_c = rx - np.mean(rx)
    ry_c = ry - np.mean(ry)
    denom = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
    if denom <= eps:
        return None
    return float(np.clip(np.dot(rx_c, ry_c) / denom, -1.0, 1.0))


def _nn_recall_at_k(
    sim_f: np.ndarray, sim_q: np.ndarray, ks=(1, 5, 10)
) -> dict[int, float | None]:
    """Mean nearest-neighbor overlap fraction |NN_k(float) & NN_k(quant)| / k."""
    n = sim_f.shape[0]
    recalls: dict[int, float | None] = {}
    if n < 2:
        return {k: None for k in ks}

    masked_f = sim_f.copy()
    masked_q = sim_q.copy()
    np.fill_diagonal(masked_f, -np.inf)
    np.fill_diagonal(masked_q, -np.inf)

    for k in ks:
        if n <= k:
            recalls[k] = None
            continue
        overlaps = []
        for f_row, q_row in zip(masked_f, masked_q):
            top_f = set(np.argpartition(f_row, -k)[-k:])
            top_q = set(np.argpartition(q_row, -k)[-k:])
            overlaps.append(len(top_f & top_q) / k)
        recalls[k] = float(np.mean(overlaps))
    return recalls


def _embedding_cross_sample_metrics(
    float_embs: np.ndarray, quant_embs: np.ndarray, ks=(1, 5, 10)
) -> dict[str, float | None]:
    """Compute pooled fidelity, pairwise similarity preservation, and NN Recall@k."""
    f64 = float_embs.astype(np.float64, copy=False)
    q64 = quant_embs.astype(np.float64, copy=False)
    n = f64.shape[0]

    pooled_cosine = _rowwise_cosine_similarity(f64, q64)
    pooled_signal_power = float(np.sum(f64 * f64))
    pooled_noise_power = float(np.sum((f64 - q64) ** 2))
    pooled_sqnr = _sqnr_db(pooled_signal_power, pooled_noise_power)

    pairwise_spearman: float | None = None
    pairwise_sim_mae: float | None = None
    nn_recalls: dict[int, float | None] = {k: None for k in ks}

    if n >= 2:
        f_unit = _l2_normalize(f64)
        q_unit = _l2_normalize(q64)
        sim_f = f_unit @ f_unit.T
        sim_q = q_unit @ q_unit.T
        iu = np.triu_indices(n, k=1)
        f_pairs = sim_f[iu]
        q_pairs = sim_q[iu]
        pairwise_sim_mae = float(np.mean(np.abs(f_pairs - q_pairs)))
        if n >= 3:
            pairwise_spearman = _spearman_rank_corr(f_pairs, q_pairs)
        nn_recalls = _nn_recall_at_k(sim_f, sim_q, ks=ks)

    return {
        "pooled_cosine_sim": pooled_cosine,
        "pooled_sqnr_db": pooled_sqnr,
        "pairwise_spearman": pairwise_spearman,
        "pairwise_sim_mae": pairwise_sim_mae,
        "nn_recall_1": nn_recalls[1],
        "nn_recall_5": nn_recalls[5],
        "nn_recall_10": nn_recalls[10],
    }


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax along the last axis."""
    x = logits.astype(np.float64, copy=False)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _kl_divergence(float_out: np.ndarray, quant_out: np.ndarray) -> float:
    """Mean KL(float || quant) over the batch (nats).

    Uses model outputs directly when they already form a probability simplex
    (post-softmax), and applies softmax along the last axis when outputs are
    unnormalized logits.
    """
    p, q = _as_class_outputs(float_out, quant_out)
    # Avoid log(0); tiny mass does not change the comparison meaningfully.
    eps = 1e-12
    if _is_probability_distribution(p):
        probs_p = np.clip(p.astype(np.float64, copy=False), 0.0, None) + eps
        probs_q = np.clip(q.astype(np.float64, copy=False), 0.0, None) + eps
        probs_p /= np.sum(probs_p, axis=-1, keepdims=True)
        probs_q /= np.sum(probs_q, axis=-1, keepdims=True)
        log_p = np.log(probs_p)
        log_q = np.log(probs_q)
    else:
        log_p = _log_softmax(p)
        log_q = _log_softmax(q)
        probs_p = np.exp(log_p)
    kl = np.sum(probs_p * (log_p - log_q), axis=-1)
    return float(np.mean(kl))


def _topk_class_matches(
    float_out: np.ndarray, quant_out: np.ndarray, ks=(1, 5, 10)
) -> dict[int, float | None]:
    """Count overlapping top-k class indices between float and quantized outputs.

    Treats the last axis as the class dimension. Returns the mean overlap count
    over the batch for each k (e.g. top-5 match is in [0, 5]), or ``None`` when
    the model has fewer than ``k`` classes.
    """
    float_probs, quant_probs = _as_class_outputs(float_out, quant_out)
    num_classes = float_probs.shape[-1]

    matches: dict[int, float | None] = {}
    for k in ks:
        if num_classes < k:
            matches[k] = None
            continue
        per_sample = []
        for f_row, q_row in zip(float_probs, quant_probs):
            top_f = set(np.argpartition(f_row, -k)[-k:])
            top_q = set(np.argpartition(q_row, -k)[-k:])
            per_sample.append(len(top_f & top_q))
        matches[k] = float(np.mean(per_sample))
    return matches


def _evaluate_outputs(
    output_pairs: Iterable[tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]],
    task_arg: str = "auto",
) -> dict[str, float | str | bool | None]:
    """Evaluate unified and task-specific metrics over ``(float_out, quant_out, feed)``."""
    task: str | None = None
    auto_detected = False

    abs_err_sum = 0.0
    elem_count = 0
    max_diff = 0.0
    signal_power = 0.0
    noise_power = 0.0
    cosine_sum = 0.0
    pearson_sum = 0.0
    row_count = 0

    kl_sum = 0.0
    topk_sums: dict[int, float | None] = {1: 0.0, 5: 0.0, 10: 0.0}
    num_feeds = 0

    float_reps: list[np.ndarray] = []
    quant_reps: list[np.ndarray] = []

    for float_out, quant_out, feed in output_pairs:
        float_arr = np.asarray(float_out)
        quant_arr = np.asarray(quant_out)
        assert (
            float_arr.shape == quant_arr.shape
        ), f"Output shape mismatch: float {float_arr.shape} vs quant {quant_arr.shape}"

        if task is None:
            task, auto_detected = _resolve_task_mode(task_arg, float_arr, feed)

        num_feeds += 1

        if task == "embedding":
            mask = _extract_attention_mask(feed, float_arr.shape)
            valid_f = _valid_token_vectors(float_arr, mask).astype(
                np.float64, copy=False
            )
            valid_q = _valid_token_vectors(quant_arr, mask).astype(
                np.float64, copy=False
            )
            float_reps.append(_pool_embeddings(float_arr, mask))
            quant_reps.append(_pool_embeddings(quant_arr, mask))
        else:
            valid_f_raw, valid_q_raw = _as_class_outputs(float_arr, quant_arr)
            valid_f = valid_f_raw.astype(np.float64, copy=False)
            valid_q = valid_q_raw.astype(np.float64, copy=False)
            float_reps.append(
                float_arr.astype(np.float64, copy=False).reshape(
                    float_arr.shape[0], -1
                )
            )
            quant_reps.append(
                quant_arr.astype(np.float64, copy=False).reshape(
                    quant_arr.shape[0], -1
                )
            )
            kl_sum += _kl_divergence(float_arr, quant_arr)
            topk_matches = _topk_class_matches(float_arr, quant_arr)
            for k in (1, 5, 10):
                if topk_matches[k] is None or topk_sums[k] is None:
                    topk_sums[k] = None
                else:
                    topk_sums[k] += topk_matches[k]

        diff = valid_f - valid_q
        abs_diff = np.abs(diff)
        abs_err_sum += float(np.sum(abs_diff))
        elem_count += int(diff.size)
        sample_max = float(np.max(abs_diff)) if abs_diff.size else 0.0
        if sample_max > max_diff:
            max_diff = sample_max
        signal_power += float(np.sum(valid_f * valid_f))
        noise_power += float(np.sum(diff * diff))

        cos_vals = _rowwise_cosine_values(valid_f, valid_q)
        pearson_vals = _rowwise_pearson_values(valid_f, valid_q)
        cosine_sum += float(np.sum(cos_vals))
        pearson_sum += float(np.sum(pearson_vals))
        row_count += int(valid_f.shape[0])

    if num_feeds == 0 or task is None:
        raise ValueError("No outputs provided for evaluation")

    all_float_reps = np.concatenate(float_reps, axis=0)
    all_quant_reps = np.concatenate(quant_reps, axis=0)

    metrics: dict[str, float | str | bool | None] = {
        "task": task,
        "task_auto_detected": auto_detected,
        "mean_absolute_error": abs_err_sum / elem_count,
        "max_absolute_error": max_diff,
        "rmse": float(np.sqrt(noise_power / elem_count)),
        "rel_l2_error": _rel_l2_error(signal_power, noise_power),
        "sqnr_db": _sqnr_db(signal_power, noise_power),
        "cosine_sim": cosine_sum / row_count,
        "pearson_r": pearson_sum / row_count,
        "linear_cka": _linear_cka(all_float_reps, all_quant_reps),
        "kl_divergence": None,
        "top1_matches": None,
        "top5_matches": None,
        "top10_matches": None,
        "pooled_cosine_sim": None,
        "pooled_sqnr_db": None,
        "pairwise_spearman": None,
        "pairwise_sim_mae": None,
        "nn_recall_1": None,
        "nn_recall_5": None,
        "nn_recall_10": None,
    }

    if task == "classification":
        metrics["kl_divergence"] = kl_sum / num_feeds
        for k in (1, 5, 10):
            total = topk_sums[k]
            metrics[f"top{k}_matches"] = (
                None if total is None else total / num_feeds
            )
    else:
        metrics.update(
            _embedding_cross_sample_metrics(all_float_reps, all_quant_reps)
        )

    return metrics


def _fmt_metric(value: float | None, fmt: str = ".6f") -> str:
    if value is None:
        return "N/A"
    return format(value, fmt)


def _print_report(
    float_latency: float,
    quant_latency: float,
    speedup: float,
    metrics: dict[str, float | str | bool | None],
    num_inputs: int,
) -> None:
    task = str(metrics["task"])
    source = "auto-detected" if metrics["task_auto_detected"] else "explicit"

    print("\n" + "=" * 40)
    print(" LATENCY")
    print("=" * 40)
    print(f"Float32 Latency:              {float_latency:.2f} ms")
    print(f"Int8 Latency:                 {quant_latency:.2f} ms")
    print(f"Speedup factor:               {speedup:.2f}x")
    print("\n" + "=" * 40)
    print(f" ACCURACY (over {num_inputs} input(s), task={task} [{source}])")
    print("=" * 40)
    print(f"Mean Absolute Error (MAE):    {_fmt_metric(metrics['mean_absolute_error'])}")
    print(f"Max Absolute Difference:      {_fmt_metric(metrics['max_absolute_error'])}")
    print(f"RMSE:                         {_fmt_metric(metrics['rmse'])}")
    print(f"Relative L2 Error:            {_fmt_metric(metrics['rel_l2_error'])}")
    print(f"SQNR [dB]:                    {_fmt_metric(metrics['sqnr_db'], '.2f')}")
    print(f"Cosine Similarity:            {_fmt_metric(metrics['cosine_sim'])}")
    print(f"Pearson Correlation (r):      {_fmt_metric(metrics['pearson_r'])}")
    print(f"Linear CKA:                   {_fmt_metric(metrics['linear_cka'])}")

    if task == "classification":
        print("-" * 40)
        print(" CLASSIFICATION METRICS")
        print("-" * 40)
        print(
            f"KL(float || quant) [nats]:    {_fmt_metric(metrics['kl_divergence'])}"
        )
        print(
            f"Top-1 class matches:          {_fmt_metric(metrics['top1_matches'], '.2f')} / 1"
        )
        print(
            f"Top-5 class matches:          {_fmt_metric(metrics['top5_matches'], '.2f')} / 5"
        )
        print(
            f"Top-10 class matches:         {_fmt_metric(metrics['top10_matches'], '.2f')} / 10"
        )
    else:
        print("-" * 40)
        print(" EMBEDDING METRICS")
        print("-" * 40)
        print(
            f"Pooled Cosine Similarity:     {_fmt_metric(metrics['pooled_cosine_sim'])}"
        )
        print(
            f"Pooled SQNR [dB]:             {_fmt_metric(metrics['pooled_sqnr_db'], '.2f')}"
        )
        print(
            f"Pairwise Spearman (rho):      {_fmt_metric(metrics['pairwise_spearman'])}"
        )
        print(
            f"Pairwise Similarity MAE:      {_fmt_metric(metrics['pairwise_sim_mae'])}"
        )
        print(
            f"NN Recall@1:                  {_fmt_metric(metrics['nn_recall_1'], '.4f')}"
        )
        print(
            f"NN Recall@5:                  {_fmt_metric(metrics['nn_recall_5'], '.4f')}"
        )
        print(
            f"NN Recall@10:                 {_fmt_metric(metrics['nn_recall_10'], '.4f')}"
        )


def _build_csv_row(
    speedup: float,
    metrics: dict[str, float | str | bool | None],
    method_type: str,
) -> dict[str, float | str | None]:
    row: dict[str, float | str | None] = {
        "speedup": speedup,
        "type": method_type,
    }
    for field in CSV_FIELDNAMES:
        if field in row:
            continue
        row[field] = metrics.get(field)
    return {field: row[field] for field in CSV_FIELDNAMES}


def _write_results_csv(
    output_file: str, results: dict[str, float | str | None]
) -> None:
    is_empty = (
        not os.path.isfile(output_file) or os.path.getsize(output_file) == 0
    )
    with open(output_file, mode="a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if is_empty:
            writer.writeheader()
        writer.writerow(results)


def _compare_models(
    float_model_path: str,
    quant_model_path: str,
    feeds: list[dict[str, np.ndarray]],
    task: str = "auto",
) -> tuple[float, dict[str, float | str | bool | None]]:
    import onnxruntime as ort

    print("Loading models into ONNX Runtime...")
    providers = ["CPUExecutionProvider"]

    sess_float = ort.InferenceSession(float_model_path, providers=providers)
    sess_quant = ort.InferenceSession(quant_model_path, providers=providers)

    # Latency: benchmark once on the first validation input.
    latency_dict = feeds[0]
    _ = sess_float.run(None, latency_dict)
    start_time = time.perf_counter()
    for _ in range(100):
        _ = sess_float.run(None, latency_dict)
    float_latency = (time.perf_counter() - start_time) / 100 * 1000  # convert to ms

    _ = sess_quant.run(None, latency_dict)
    start_time = time.perf_counter()
    for _ in range(100):
        _ = sess_quant.run(None, latency_dict)
    quant_latency = (time.perf_counter() - start_time) / 100 * 1000  # convert to ms

    def _run_outputs():
        for feed in feeds:
            float_out = sess_float.run(None, feed)[0]
            quant_out = sess_quant.run(None, feed)[0]
            yield float_out, quant_out, feed

    metrics = _evaluate_outputs(_run_outputs(), task_arg=task)
    speedup = float_latency / quant_latency
    _print_report(float_latency, quant_latency, speedup, metrics, len(feeds))
    return speedup, metrics


def _parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Compare quantized model against original float model."
    )
    parser.add_argument("float_model", type=str, help="original float model")
    parser.add_argument(
        "quant_model",
        type=str,
        help="quantized model",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="path to an input file or a directory of validation data (images, .npy, or .npz)",
    )
    parser.add_argument(
        "--type",
        type=str,
        required=True,
        help="quantization method type",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=TASK_CHOICES,
        default="auto",
        help=(
            "evaluation task mode: 'auto' detects classification vs embedding "
            "from the model output and input signature (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "-o",
        "--output-file",
        dest="output_file",
        type=str,
        help="output file with results",
        default="perf_info.csv",
    )

    return parser.parse_args(argv)


def _main():
    args = _parse_args()

    from ort_quantize import load_inputs_for_model

    feeds = load_inputs_for_model(args.float_model, args.input)
    if not feeds:
        raise SystemExit(f"No validation inputs found in {args.input}")
    print(f"Scoring {len(feeds)} validation input(s) from {args.input}")
    speedup, metrics = _compare_models(
        args.float_model, args.quant_model, feeds, task=args.task
    )

    results = _build_csv_row(speedup, metrics, args.type)
    _write_results_csv(args.output_file, results)


if __name__ == "__main__":
    _main()
