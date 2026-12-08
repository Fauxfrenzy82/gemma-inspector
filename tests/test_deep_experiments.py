from app.services.deep_experiments import _numerical_invariants


def test_synthetic_numerical_kernels_preserve_invariants():
    result = _numerical_invariants(None)
    assert result["all_invariants_pass"] is True
    assert abs(result["moe_softmax_sum"] - 1.0) < 1e-12
    assert abs(result["moe_renormalized_top_k_sum"] - 1.0) < 1e-12
    assert result["rope_rotation_norm_absolute_error"] < 1e-12
    assert all(abs(x - 1.0) < 1e-12 for x in result["causal_attention_row_sums"])
