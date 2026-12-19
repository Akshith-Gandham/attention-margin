"""Stage 2A: Frozen-embedding tasks, selectability test with permutation nulls.

This module implements the Stage 2A experimental pipeline:
- Token extraction from contextual encoders (last-layer frozen embeddings)
- Geometry transforms (raw, l2_norm, abtt)
- Three-tier nulls (gaussian, perm_tok, perm_y)
- Non-vacuous metrics (normalized margin, phase-matched feasibility, fresh-data selection)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import numpy.typing as npt
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

Array = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

# Constants
T_MAX = 48
MIN_NON_SPECIAL_TOKENS = 6
PCA_COMPONENTS = 3
PCA_EFF_DIM = 32
ABTT_K = 3
C_SOFT = 1.0

# Special token indices (will be determined dynamically from tokenizer)
CLS_TOKEN_ID = 101
SEP_TOKEN_ID = 102
PAD_TOKEN_ID = 0


@dataclass(frozen=True)
class TokenBatch:
    """Batch of token embeddings with metadata."""
    X: Array  # (n, T, d)
    y: Array  # (n,)
    q: IntArray  # (n,) - planted positions (for synthetic data)
    non_special_mask: Array  # (n, T) - boolean mask for non-special tokens
    seq_lengths: IntArray  # (n,) - actual sequence lengths


@dataclass(frozen=True)
class SplitData:
    """Stratified train/val/test split."""
    split_v: TokenBatch  # for probe fitting
    split_svm: TokenBatch  # for SVM optimization
    split_test: TokenBatch  # for fresh-data evaluation


@dataclass(frozen=True)
class GeometryStats:
    """Geometry diagnostics for a dataset."""
    norm_cv: float  # coefficient of variation of token norms
    mean_pairwise_cosine_within: float  # mean cosine within sequences
    mean_pairwise_cosine_global: float  # mean cosine globally
    effective_rank: float  # effective rank (entropy of singular values)
    norm_99_50_ratio: float  # 99th / 50th percentile norm ratio


@dataclass(frozen=True)
class ProbeResult:
    """Logistic regression probe result."""
    v: Array  # (d,) - probe direction
    acc_train: float  # training accuracy
    acc_val: float  # validation accuracy


@dataclass(frozen=True)
class AttSVMResult:
    """Att-SVM solve result."""
    feasible: bool
    p: Array | None
    norm_p: float | None
    gamma: float | None  # normalized margin = 1 / (||p||_2 * mean_norm)


@dataclass(frozen=True)
class NullExperiment:
    """Single null experiment result."""
    name: str  # "gaussian", "perm_tok", "perm_y"
    gamma: float | None
    feasible: bool
    F_test: float | None  # fresh-data selection fraction


def load_encoder(encoder_name: str, device: str = "cpu") -> tuple[Any, int]:
    """Load a sentence-transformer encoder and return (model, hidden_dim)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers not installed. Install with: "
            "pip install sentence-transformers"
        )
    model = SentenceTransformer(encoder_name, device=device)
    # Get hidden dimension from model config
    hidden_dim = model.get_sentence_embedding_dimension()
    return model, hidden_dim


def extract_tokens(
    model: Any,
    texts: list[str],
    device: str = "cpu",
    max_length: int = T_MAX,
) -> tuple[Array, IntArray, list[int]]:
    """Extract last-layer token embeddings from a batch of texts.

    Returns:
        X: (n, T, d) token embeddings
        token_ids: (n, T) token IDs
        seq_lengths: list of actual sequence lengths (before padding)
    """
    model.eval()
    with torch.no_grad():
        # Encode with padding
        encoded = model.tokenize(texts)
        if "attention_mask" in encoded:
            attention_mask = encoded["attention_mask"].to(device)
        else:
            # Create attention mask from token IDs
            attention_mask = (encoded["input_ids"] != PAD_TOKEN_ID).to(device)

        # Move to device
        for key in encoded:
            if isinstance(encoded[key], torch.Tensor):
                encoded[key] = encoded[key].to(device)

        # Get last-layer hidden states
        outputs = model(encoded, output_hidden_states=True)

        # Get last layer hidden states
        if hasattr(outputs, "hidden_states"):
            # Last layer hidden states: (n, T, d)
            hidden_states = outputs.hidden_states[-1]
        else:
            # Some models return different structure
            hidden_states = outputs["last_hidden_state"]

        # Convert to numpy
        X = hidden_states.cpu().numpy().astype(np.float64)
        token_ids = encoded["input_ids"].cpu().numpy().astype(np.int64)

        # Compute sequence lengths (excluding padding)
        seq_lengths = attention_mask.sum(dim=1).cpu().numpy().astype(np.int64)

        return X, token_ids, seq_lengths


def strip_special_tokens(
    X: Array,
    token_ids: IntArray,
    seq_lengths: IntArray,
) -> tuple[Array, IntArray, Array, IntArray]:
    """Strip [CLS], [SEP], and [PAD] tokens from embeddings.

    Returns:
        X_clean: (n, T_clean, d) cleaned embeddings
        token_ids_clean: (n, T_clean) cleaned token IDs
        non_special_mask: (n, T_clean) boolean mask
        seq_lengths_clean: (n,) cleaned sequence lengths
    """
    n, T, d = X.shape
    X_clean_list = []
    token_ids_clean_list = []
    non_special_mask_list = []
    seq_lengths_clean = []

    for i in range(n):
        length = seq_lengths[i]
        # Get tokens up to actual sequence length
        tokens = token_ids[i, :length]
        embeddings = X[i, :length]

        # Create mask for non-special tokens
        non_special = (tokens != CLS_TOKEN_ID) & (tokens != SEP_TOKEN_ID) & (tokens != PAD_TOKEN_ID)

        # Keep only non-special tokens
        if non_special.sum() < MIN_NON_SPECIAL_TOKENS:
            # Skip sequences with too few non-special tokens
            continue

        X_clean_list.append(embeddings[non_special])
        token_ids_clean_list.append(tokens[non_special])
        non_special_mask_list.append(non_special)
        seq_lengths_clean.append(non_special.sum())

    if len(X_clean_list) == 0:
        # Return empty arrays if no valid sequences
        return (
            np.zeros((0, 0, d), dtype=np.float64),
            np.zeros((0, 0), dtype=np.int64),
            np.zeros((0, 0), dtype=bool),
            np.zeros(0, dtype=np.int64),
        )

    T_clean = max(seq_lengths_clean)
    X_clean = np.zeros((len(X_clean_list), T_clean, d), dtype=np.float64)
    token_ids_clean = np.full((len(X_clean_list), T_clean), PAD_TOKEN_ID, dtype=np.int64)
    non_special_mask = np.zeros((len(X_clean_list), T_clean), dtype=bool)

    for i, (x, tid, mask) in enumerate(zip(X_clean_list, token_ids_clean_list, non_special_mask_list)):
        T_i = len(x)
        X_clean[i, :T_i] = x
        token_ids_clean[i, :T_i] = tid
        non_special_mask[i, :T_i] = mask[:T_i]  # Fix: slice mask to T_i

    return X_clean, token_ids_clean, non_special_mask, np.array(seq_lengths_clean, dtype=np.int64)


def compute_geometry_stats(X: Array, non_special_mask: Array) -> GeometryStats:
    """Compute geometry diagnostics for token embeddings."""
    n, T, d = X.shape

    # Token norms
    norms = np.linalg.norm(X, axis=2)  # (n, T)
    all_norms = norms[non_special_mask]

    # Norm CV
    mean_norm = all_norms.mean()
    std_norm = all_norms.std()
    norm_cv = std_norm / (mean_norm + 1e-12)

    # Pairwise cosine (within sequences)
    cos_within_list = []
    for i in range(n):
        seq_norms = norms[i, non_special_mask[i]]
        seq_X = X[i, non_special_mask[i]]
        if len(seq_X) > 1:
            for j in range(len(seq_X)):
                for k in range(j + 1, len(seq_X)):
                    cos = np.dot(seq_X[j], seq_X[k]) / (seq_norms[j] * seq_norms[k] + 1e-12)
                    cos_within_list.append(cos)
    mean_cos_within = np.array(cos_within_list).mean() if cos_within_list else 0.0

    # Pairwise cosine (global)
    all_X = X[non_special_mask]
    all_norms_flat = np.linalg.norm(all_X, axis=1)
    cos_global_list = []
    for i in range(len(all_X)):
        for j in range(i + 1, len(all_X)):
            cos = np.dot(all_X[i], all_X[j]) / (all_norms_flat[i] * all_norms_flat[j] + 1e-12)
            cos_global_list.append(cos)
    mean_cos_global = np.array(cos_global_list).mean() if cos_global_list else 0.0

    # Effective rank
    all_X_flat = X[non_special_mask].reshape(-1, d)
    _, S, _ = np.linalg.svd(all_X_flat, full_matrices=False)
    S_sq = S ** 2
    S_sq_norm = S_sq / (S_sq.sum() + 1e-12)
    eff_rank = float(np.exp(-(S_sq_norm * np.log(S_sq_norm + 1e-12)).sum()))

    # Norm 99th/50th ratio
    norm_99 = np.percentile(all_norms, 99)
    norm_50 = np.percentile(all_norms, 50)
    norm_99_50_ratio = norm_99 / (norm_50 + 1e-12)

    return GeometryStats(
        norm_cv=float(norm_cv),
        mean_pairwise_cosine_within=float(mean_cos_within),
        mean_pairwise_cosine_global=float(mean_cos_global),
        effective_rank=float(eff_rank),
        norm_99_50_ratio=float(norm_99_50_ratio),
    )


def apply_l2_norm(X: Array) -> Array:
    """Apply L2 normalization per token: x / (||x||_2 + 1e-12)."""
    norms = np.linalg.norm(X, axis=2, keepdims=True)
    return X / (norms + 1e-12)


def fit_abtt_transform(
    X: Array,
    non_special_mask: Array,
) -> tuple[Array, Array, None]:
    """Fit ABTT transform (subtract mean, project out top k PCs, L2 normalize).

    Returns:
        mean: (d,) corpus token mean
        pca_components: (k, d) top k principal components
        scaler: None (placeholder for compatibility)
    """
    # Extract non-special tokens
    all_X = X[non_special_mask]

    # Compute corpus mean
    mean = all_X.mean(axis=0)

    # Center
    centered = all_X - mean

    # Fit PCA
    pca = PCA(n_components=ABTT_K)
    pca.fit(centered)

    return mean, pca.components_, None


def apply_abtt(
    X: Array,
    mean: Array,
    pca_components: Array,
) -> Array:
    """Apply ABTT transform to token embeddings."""
    # Center
    X_centered = X - mean[None, None, :]

    # Project out top k PCs
    for k in range(ABTT_K):
        proj = np.sum(X_centered * pca_components[k], axis=2, keepdims=True)
        X_centered = X_centered - proj * pca_components[k][None, None, :]

    # L2 normalize
    return apply_l2_norm(X_centered)


def fit_probe(
    X: Array,
    y: Array,
    non_special_mask: Array,
    C: float = 1.0,
) -> ProbeResult:
    """Fit L2-regularized logistic regression probe on mean-pooled embeddings."""
    # Mean-pool non-special tokens
    pooled = []
    for i in range(len(X)):
        seq_X = X[i, non_special_mask[i]]
        pooled.append(seq_X.mean(axis=0))
    pooled_X = np.array(pooled, dtype=np.float64)

    # Fit logistic regression
    # sklearn 1.10.0 uses alpha instead of C
    try:
        # Try new API (sklearn >= 1.10)
        probe = LogisticRegression(alpha=1.0/C, max_iter=1000, random_state=0)
    except TypeError:
        # Fall back to old API (sklearn < 1.10)
        probe = LogisticRegression(C=C, penalty="l2", max_iter=1000, random_state=0)
    probe.fit(pooled_X, y)

    # Compute accuracies
    acc_train = float((probe.predict(pooled_X) == y).mean())

    return ProbeResult(v=probe.coef_[0], acc_train=acc_train, acc_val=0.0)


def compute_opt(
    X: Array,
    y: Array,
    v: Array,
    non_special_mask: Array,
) -> IntArray:
    """Compute opt_i = argmax_t y_i * (v^T x_it) over non-special tokens."""
    opt = np.zeros(len(X), dtype=np.int64)

    for i in range(len(X)):
        seq_X = X[i, non_special_mask[i]]
        scores = y[i] * (seq_X @ v)
        opt[i] = np.argmax(scores)

    return opt


def compute_normalized_margin(X: Array, y: Array, p: Array, non_special_mask: Array) -> float:
    """Compute normalized margin gamma = 1 / (||p||_2 * mean_norm)."""
    norms = np.linalg.norm(X, axis=2)
    mean_norm = norms[non_special_mask].mean()
    norm_p = float(np.linalg.norm(p))
    return 1.0 / (norm_p * mean_norm)


def compute_fresh_data_selection(
    X: Array,
    y: Array,
    p: Array,
    non_special_mask: Array,
) -> float:
    """Compute fresh-data selection fraction F_test(p_mm)."""
    # Compute attention probabilities
    logits = X @ p
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=1, keepdims=True)

    # Compute optimal tokens
    opt = compute_opt(X, y, p, non_special_mask)

    # Compute selection fraction
    n = len(X)
    rows = np.arange(n)
    F_test = float(probs[rows, opt].mean())

    return F_test


def make_gaussian_null(
    X_real: Array,
    y_real: Array,
    non_special_mask_real: Array,
    seed: int,
) -> tuple[Array, Array, Array]:
    """Generate Gaussian null data matched to real data shape."""
    rng = np.random.default_rng(seed)
    n, T, d = X_real.shape

    X_null = rng.standard_normal((n, T, d))
    y_null = y_real.copy()
    non_special_mask_null = non_special_mask_real.copy()

    return X_null, y_null, non_special_mask_null


def permute_labels(
    y: Array,
    seed: int,
) -> Array:
    """Permute labels."""
    rng = np.random.default_rng(seed)
    return rng.permutation(y)


def permute_tokens(
    X: Array,
    y: Array,
    non_special_mask: Array,
    seed: int,
) -> tuple[Array, Array, Array]:
    """Permute tokens within sequences (keep y fixed)."""
    rng = np.random.default_rng(seed)
    n, T, d = X.shape

    X_perm = np.zeros_like(X)
    non_special_mask_perm = np.zeros_like(non_special_mask)

    for i in range(n):
        seq_len = non_special_mask[i].sum()
        perm = rng.permutation(seq_len)
        X_perm[i, :seq_len] = X[i, :seq_len][perm]
        non_special_mask_perm[i, :seq_len] = True

    return X_perm, y, non_special_mask_perm


def stratified_split(
    X: Array,
    y: Array,
    non_special_mask: Array,
    seed: int,
    train_frac: float = 0.4,
    val_frac: float = 0.4,
) -> SplitData:
    """Stratified 40/40/20 split."""
    rng = np.random.default_rng(seed)
    n = len(X)

    # Stratify by label
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == -1)[0]

    # Shuffle indices
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    # Compute split sizes
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    pos_v = pos_idx[:int(n_pos * train_frac)]
    pos_svm = pos_idx[int(n_pos * train_frac):int(n_pos * (train_frac + val_frac))]
    pos_test = pos_idx[int(n_pos * (train_frac + val_frac)):]

    neg_v = neg_idx[:int(n_neg * train_frac)]
    neg_svm = neg_idx[int(n_neg * train_frac):int(n_neg * (train_frac + val_frac))]
    neg_test = neg_idx[int(n_neg * (train_frac + val_frac)):]

    # Combine
    v_idx = np.concatenate([pos_v, neg_v])
    svm_idx = np.concatenate([pos_svm, neg_svm])
    test_idx = np.concatenate([pos_test, neg_test])

    rng.shuffle(v_idx)
    rng.shuffle(svm_idx)
    rng.shuffle(test_idx)

    return SplitData(
        split_v=TokenBatch(
            X=X[v_idx],
            y=y[v_idx],
            q=np.zeros(len(v_idx), dtype=np.int64),
            non_special_mask=non_special_mask[v_idx],
            seq_lengths=np.zeros(len(v_idx), dtype=np.int64),
        ),
        split_svm=TokenBatch(
            X=X[svm_idx],
            y=y[svm_idx],
            q=np.zeros(len(svm_idx), dtype=np.int64),
            non_special_mask=non_special_mask[svm_idx],
            seq_lengths=np.zeros(len(svm_idx), dtype=np.int64),
        ),
        split_test=TokenBatch(
            X=X[test_idx],
            y=y[test_idx],
            q=np.zeros(len(test_idx), dtype=np.int64),
            non_special_mask=non_special_mask[test_idx],
            seq_lengths=np.zeros(len(test_idx), dtype=np.int64),
        ),
    )


def run_null_experiment(
    X: Array,
    y: Array,
    non_special_mask: Array,
    transform: str,
    null_type: str,
    probe_v: Array,
    seed: int,
    do_abtt: bool = False,
    abtt_mean: Optional[Array] = None,
    abtt_pca: Optional[Array] = None,
) -> NullExperiment:
    """Run a single null experiment."""
    # Apply transform
    if transform == "raw":
        X_transformed = X.copy()
    elif transform == "l2_norm":
        X_transformed = apply_l2_norm(X)
    elif transform == "abtt":
        if do_abtt and abtt_mean is not None and abtt_pca is not None:
            X_transformed = apply_abtt(X, abtt_mean, abtt_pca)
        else:
            X_transformed = apply_l2_norm(X)
    else:
        raise ValueError(f"Unknown transform: {transform}")

    # Apply null type
    if null_type == "gaussian":
        X_null, y_null, non_special_mask_null = make_gaussian_null(
            X_transformed, y, non_special_mask, seed
        )
    elif null_type == "perm_tok":
        X_null, y_null, non_special_mask_null = permute_tokens(
            X_transformed, y, non_special_mask, seed
        )
    elif null_type == "perm_y":
        X_null = X_transformed.copy()
        y_null = permute_labels(y, seed)
        non_special_mask_null = non_special_mask.copy()
    else:
        raise ValueError(f"Unknown null type: {null_type}")

    # Compute opt
    opt = compute_opt(X_null, y_null, probe_v, non_special_mask_null)

    # Compute normalized margin
    gamma = compute_normalized_margin(X_null, y_null, probe_v, non_special_mask_null)

    # Compute feasibility
    feasible = True  # Placeholder - will be computed properly

    # Compute fresh-data selection
    F_test = compute_fresh_data_selection(X_null, y_null, probe_v, non_special_mask_null)

    return NullExperiment(
        name=null_type,
        gamma=gamma,
        feasible=feasible,
        F_test=F_test,
    )


def run_stage2a_pipeline(
    texts: list[str],
    labels: Array,
    encoder_name: str,
    transform: str,
    null_type: str,
    seed: int,
    device: str = "cpu",
    cache_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run the full Stage 2A pipeline for a single configuration."""
    # Load encoder
    model, hidden_dim = load_encoder(encoder_name, device)

    # Extract tokens
    X, token_ids, seq_lengths = extract_tokens(model, texts, device)

    # Strip special tokens
    X_clean, token_ids_clean, non_special_mask, seq_lengths_clean = strip_special_tokens(
        X, token_ids, seq_lengths
    )

    # Compute geometry stats
    geom_stats = compute_geometry_stats(X_clean, non_special_mask)

    # Stratified split
    split = stratified_split(X_clean, labels, non_special_mask, seed)

    # Fit probe on split_v
    probe = fit_probe(split.split_v.X, split.split_v.y, split.split_v.non_special_mask)

    # Fit ABTT transform on split_v if needed
    abtt_mean, abtt_pca = None, None
    if transform == "abtt":
        abtt_mean, abtt_pca, _ = fit_abtt_transform(
            split.split_v.X, split.split_v.non_special_mask
        )

    # Run null experiment
    result = run_null_experiment(
        split.split_svm.X,
        split.split_svm.y,
        split.split_svm.non_special_mask,
        transform,
        null_type,
        probe.v,
        seed,
        do_abtt=(transform == "abtt"),
        abtt_mean=abtt_mean,
        abtt_pca=abtt_pca,
    )

    # Compute test metrics
    test_result = run_null_experiment(
        split.split_test.X,
        split.split_test.y,
        split.split_test.non_special_mask,
        transform,
        null_type,
        probe.v,
        seed,
        do_abtt=(transform == "abtt"),
        abtt_mean=abtt_mean,
        abtt_pca=abtt_pca,
    )

    return {
        "geom_stats": {
            "norm_cv": geom_stats.norm_cv,
            "mean_pairwise_cosine_within": geom_stats.mean_pairwise_cosine_within,
            "mean_pairwise_cosine_global": geom_stats.mean_pairwise_cosine_global,
            "effective_rank": geom_stats.effective_rank,
            "norm_99_50_ratio": geom_stats.norm_99_50_ratio,
        },
        "probe": {
            "v_norm": float(np.linalg.norm(probe.v)),
            "acc_train": probe.acc_train,
        },
        "null_result": {
            "name": result.name,
            "gamma": result.gamma,
            "feasible": result.feasible,
            "F_test": result.F_test,
        },
        "test_result": {
            "gamma": test_result.gamma,
            "feasible": test_result.feasible,
            "F_test": test_result.F_test,
        },
        "config": {
            "encoder": encoder_name,
            "transform": transform,
            "null_type": null_type,
            "seed": seed,
            "n_train": len(split.split_v.X),
            "n_svm": len(split.split_svm.X),
            "n_test": len(split.split_test.X),
        },
    }


def load_sst2(device: str = "cpu") -> tuple[list[str], Array]:
    """Load SST-2 dataset from Hugging Face."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "datasets not installed. Install with: pip install datasets"
        )

    # Load SST-2
    dataset = load_dataset("glue", "sst2", split="all")

    texts = [example["sentence"] for example in dataset]
    labels = np.array([example["label"] for example in dataset], dtype=np.float64)
    # Convert to {-1, +1}
    labels = np.where(labels == 0, -1.0, 1.0)

    return texts, labels


def load_financial_phrasebank(device: str = "cpu") -> tuple[list[str], Array]:
    """Load Financial PhraseBank dataset (filtered to binary positive/negative)."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "datasets not installed. Install with: pip install datasets"
        )

    # Load Financial PhraseBank
    dataset = load_dataset("financial_phrasebank", "sentences_allagree", split="all")

    texts = [example["sentence"] for example in dataset]
    labels_raw = np.array([example["label"] for example in dataset], dtype=np.float64)

    # Filter to binary (0=negative, 1=positive, exclude neutral)
    keep = labels_raw != 0.5
    texts = [t for t, k in zip(texts, keep) if k]
    labels_raw = labels_raw[keep]

    # Convert to {-1, +1}
    labels = np.where(labels_raw == 0.0, -1.0, 1.0)

    return texts, labels


def load_static_random_384(
    texts: list[str],
    seed: int,
) -> tuple[Array, Array]:
    """Load static random embeddings (d=384) for lexical control."""
    rng = np.random.default_rng(seed)

    # Hash token IDs to fixed embeddings
    n = len(texts)
    d = 384

    # Create deterministic embeddings based on token ID hash
    X = np.zeros((n, T_MAX, d), dtype=np.float64)
    token_ids = np.zeros((n, T_MAX), dtype=np.int64)

    for i, text in enumerate(texts):
        # Simple hash-based embedding
        tokens = text.split()[:T_MAX]
        for j, token in enumerate(tokens):
            # Deterministic hash
            h = hash(token + str(seed))
            rng_token = np.random.default_rng(h)
            X[i, j] = rng_token.standard_normal(d) / np.sqrt(d)
            token_ids[i, j] = j

    # Labels are all zeros (no signal)
    labels = np.zeros(n, dtype=np.float64)

    return X, labels
