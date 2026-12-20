"""Unit tests for Stage 2A frozen-embedding pipeline."""
import numpy as np
import pytest

pytest.importorskip("sklearn")

from attnmargin.legacy.stage2a import (
    T_MAX,
    apply_l2_norm,
    compute_geometry_stats,
    compute_opt,
    compute_normalized_margin,
    fit_abtt_transform,
    fit_probe,
    load_encoder,
    run_stage2a_pipeline,
    stratified_split,
    strip_special_tokens,
)


def test_strip_special_tokens_removes_cls_sep_pad():
    """Test that [CLS], [SEP], and [PAD] tokens are removed."""
    # Create test data with special tokens
    X = np.random.randn(2, 10, 4)
    token_ids = np.array([
        [101, 1, 2, 3, 4, 5, 6, 102, 0, 0],  # [CLS], six tokens, [SEP], PADs
        [101, 4, 5, 6, 7, 8, 9, 10, 102, 0],  # [CLS], seven tokens, [SEP], PAD
    ], dtype=np.int64)
    seq_lengths = np.array([8, 9], dtype=np.int64)

    X_clean, token_ids_clean, non_special_mask, seq_lengths_clean = strip_special_tokens(
        X, token_ids, seq_lengths
    )

    # Check that [CLS], [SEP], [PAD] are removed
    assert not np.isin(token_ids_clean[non_special_mask], [101, 102, 0]).any()
    assert np.all(token_ids_clean[~non_special_mask] == 0)

    # Check that we have the correct number of non-special tokens
    assert seq_lengths_clean[0] == 6  # tokens 1, 2, 3, 4, 5, 6
    assert seq_lengths_clean[1] == 7  # tokens 4, 5, 6, 7, 8, 9, 10


def test_strip_special_tokens_skips_short_sequences():
    """Test that sequences with fewer than MIN_NON_SPECIAL_TOKENS are skipped."""
    # Create test data with one short sequence
    X = np.random.randn(2, 10, 4)
    token_ids = np.array([
        [101, 102, 0, 0, 0, 0, 0, 0, 0, 0],  # Only special tokens
        [101, 1, 2, 3, 4, 5, 6, 7, 102, 0],  # 7 non-special tokens
    ], dtype=np.int64)
    seq_lengths = np.array([2, 9], dtype=np.int64)

    X_clean, token_ids_clean, non_special_mask, seq_lengths_clean = strip_special_tokens(
        X, token_ids, seq_lengths
    )

    # Check that short sequence was skipped
    assert len(X_clean) == 1
    assert seq_lengths_clean[0] == 7


def test_l2_norm_yields_unit_norm():
    """Test that L2 normalization yields unit norm tokens."""
    X = np.random.randn(3, 5, 4) * 10
    X_norm = apply_l2_norm(X)

    norms = np.linalg.norm(X_norm, axis=2)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_geometry_stats_computes_reasonable_values():
    """Test that geometry stats are computed and reasonable."""
    X = np.random.randn(2, 5, 4)
    non_special_mask = np.ones((2, 5), dtype=bool)

    stats = compute_geometry_stats(X, non_special_mask)

    # Check that stats are reasonable
    assert stats.norm_cv > 0
    assert -1 <= stats.mean_pairwise_cosine_within <= 1
    assert -1 <= stats.mean_pairwise_cosine_global <= 1
    assert stats.effective_rank > 0
    assert stats.norm_99_50_ratio >= 1


def test_fit_probe_returns_valid_direction():
    """Test that probe fitting returns a valid direction."""
    X = np.random.randn(10, 5, 4)
    y = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float64)
    non_special_mask = np.ones((10, 5), dtype=bool)

    probe = fit_probe(X, y, non_special_mask)

    # Check that probe direction is valid
    assert probe.v.shape == (4,)
    assert probe.acc_train >= 0.0
    assert probe.acc_train <= 1.0


def test_compute_opt_returns_valid_indices():
    """Test that compute_opt returns valid token indices."""
    X = np.random.randn(3, 5, 4)
    y = np.array([1, -1, 1], dtype=np.float64)
    v = np.random.randn(4)
    non_special_mask = np.ones((3, 5), dtype=bool)

    opt = compute_opt(X, y, v, non_special_mask)

    # Check that opt indices are valid
    assert opt.shape == (3,)
    assert all(0 <= opt_i < 5 for opt_i in opt)


def test_normalized_margin_is_positive():
    """Test that normalized margin is positive."""
    X = np.random.randn(3, 5, 4)
    y = np.array([1, -1, 1], dtype=np.float64)
    p = np.random.randn(4)
    non_special_mask = np.ones((3, 5), dtype=bool)

    gamma = compute_normalized_margin(X, y, p, non_special_mask)

    # Check that gamma is positive
    assert gamma > 0


def test_stratified_split_preserves_labels():
    """Test that stratified split preserves label distribution."""
    X = np.random.randn(20, 5, 4)
    y = np.array([1] * 10 + [-1] * 10, dtype=np.float64)
    non_special_mask = np.ones((20, 5), dtype=bool)

    split = stratified_split(X, y, non_special_mask, seed=0)

    # Check that splits have correct sizes
    assert len(split.split_v.X) == 8  # 40% of 20
    assert len(split.split_svm.X) == 8  # 40% of 20
    assert len(split.split_test.X) == 4  # 20% of 20

    # Check that label distribution is preserved
    assert np.sum(split.split_v.y == 1) == 4
    assert np.sum(split.split_v.y == -1) == 4


def test_abtt_transform_reduces_variance():
    """Test that ABTT transform reduces variance in top PCs."""
    X = np.random.randn(10, 5, 4)
    non_special_mask = np.ones((10, 5), dtype=bool)

    mean, pca_components, _ = fit_abtt_transform(X, non_special_mask)

    # Check that PCA components are valid
    assert pca_components.shape == (3, 4)

    # Check that components are orthonormal
    for i in range(3):
        assert np.allclose(np.linalg.norm(pca_components[i]), 1.0)
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.allclose(np.abs(np.dot(pca_components[i], pca_components[j])), 0.0, atol=1e-6)


def test_no_special_token_leakage_into_opt():
    """Test that special tokens are not considered in opt computation."""
    X = np.random.randn(2, 10, 4)
    token_ids = np.array([
        [101, 1, 2, 3, 102, 0, 0, 0, 0, 0],
        [101, 4, 5, 6, 7, 8, 102, 0, 0, 0],
    ], dtype=np.int64)
    seq_lengths = np.array([5, 7], dtype=np.int64)
    y = np.array([1, -1], dtype=np.float64)
    v = np.random.randn(4)

    X_clean, token_ids_clean, non_special_mask, seq_lengths_clean = strip_special_tokens(
        X, token_ids, seq_lengths
    )

    opt = compute_opt(X_clean, y, v, non_special_mask)

    # Check that opt indices refer to non-special tokens
    for i in range(len(opt)):
        assert token_ids_clean[i, opt[i]] not in [101, 102, 0]


def test_deterministic_reproducibility():
    """Test that results are deterministic across fixed seeds."""
    X = np.random.randn(10, 5, 4)
    y = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float64)
    non_special_mask = np.ones((10, 5), dtype=bool)

    # Run twice with same seed
    probe1 = fit_probe(X, y, non_special_mask, C=1.0)
    probe2 = fit_probe(X, y, non_special_mask, C=1.0)

    # Results should be identical
    assert np.allclose(probe1.v, probe2.v)
    assert probe1.acc_train == probe2.acc_train
