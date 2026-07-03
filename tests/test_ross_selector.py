import pytest

from server.client_selectors.registry import (
    CANONICAL_SELECTORS,
    PLOT_LABELS,
    RESULT_FILENAMES,
    normalize_selector,
    selector_label,
    is_placeholder_selector,
)
from server.client_selectors.ross import ClientMetadata, ROSSBaseSelector, ROSSConfig, ROSSSelector, cosine_distance
from server.failure_models import inject_failures


def test_ross_selector_greedy_subset_selection():
    selector = ROSSSelector(ROSSConfig(alpha=0.0, beta=1.0, gamma=0.0, delta=0.0, lambda_corr=0.0))
    clients = [
        ClientMetadata("a", embedding_centroid=[1, 0], gradient_signature=[1, 0]),
        ClientMetadata("b", embedding_centroid=[1, 0], gradient_signature=[1, 0]),
        ClientMetadata("c", embedding_centroid=[-1, 0], gradient_signature=[-1, 0]),
    ]
    assert selector.select(clients, 2, candidate_pool_size=3) == ["a", "c"]


def test_ross_base_reliability_scoring_disables_subset_components():
    selector = ROSSBaseSelector(ROSSConfig())
    client = ClientMetadata("h1", availability_score=0.5, recovery_probability=0.8)
    assert selector.reliability_score(client) == 0.4
    assert selector.config.disable_subset_greedy is True
    assert selector.config.disable_future_coverage is True


def test_information_future_and_correlation_scores():
    selector = ROSSSelector(ROSSConfig())
    selected = [ClientMetadata("a", embedding_centroid=[1, 0], gradient_signature=[1, 0])]
    candidate = ClientMetadata("b", embedding_centroid=[-1, 0], gradient_signature=[-1, 0], future_availability_prediction=0.1, label_distribution={1: 1.0}, raw={"correlation": {"a": 0.75}})
    info, emb, grad = selector.information_diversity(candidate, selected)
    assert emb == 1.0 and grad == 1.0 and info == 1.0
    assert selector.future_coverage_score(candidate, selected) > 0.5
    assert selector.correlation_risk(candidate, selected) == 0.75


def test_selector_aliases_warn_and_normalize(capsys):
    with pytest.warns(DeprecationWarning):
        assert normalize_selector("awpsp") == "ross_base"
    with pytest.warns(DeprecationWarning):
        assert normalize_selector("subset_awpsp") == "ross"
    captured = capsys.readouterr()
    assert "Deprecated selector name. Use ross" in captured.out


def test_plot_label_names_and_result_filenames():
    assert selector_label("ross") == "ROSS"
    assert selector_label("ross_base") == "ROSS-Base"
    assert selector_label("psp_baseline") == "PSP-Baseline"
    assert "AWPSP" not in " ".join(PLOT_LABELS.values())
    assert RESULT_FILENAMES["system_overhead"] == "results/ross_system_overhead.csv"
    assert RESULT_FILENAMES["failure_models"] == "results/ross_failure_models.csv"


def test_baseline_and_failure_model_registry():
    for selector in ["random", "fedavg_random", "psp_baseline", "oort", "fedrank", "tifl", "ross_base", "ross"]:
        assert selector in CANONICAL_SELECTORS
    assert is_placeholder_selector("fedrank") is True
    assert is_placeholder_selector("tifl") is True
    clients = ["h0", "h1"]
    assert inject_failures("independent", clients, p=0.0).failed_clients == set()
    assert inject_failures("topology", clients, switch_size=2, spike_probability=1.0).failed_clients == set(clients)
