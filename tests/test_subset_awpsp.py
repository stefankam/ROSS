import math

from server.client_selectors.ross import ClientMetadata, ROSSSelector, ROSSBaseSelector, ROSSConfig, cosine_distance


def test_cosine_diversity_computation():
    assert math.isclose(cosine_distance([1, 0], [1, 0]), 0.0)
    assert math.isclose(cosine_distance([1, 0], [-1, 0]), 1.0)
    assert math.isclose(cosine_distance(None, [1, 0]), 0.5)


def test_future_coverage_score_uses_low_future_availability():
    selector = ROSSSelector(ROSSConfig())
    client = ClientMetadata(
        client_id="h1",
        label_distribution={1: 1.0},
        embedding_centroid=[1, 0],
        future_availability_prediction=0.2,
    )
    assert selector.future_coverage_score(client, []) > 0.5


def test_greedy_subset_selection_prefers_diverse_second_client():
    selector = ROSSSelector(ROSSConfig(alpha=0.0, beta=1.0, gamma=0.0, delta=0.0, lambda_corr=0.0))
    clients = [
        ClientMetadata("a", embedding_centroid=[1, 0], gradient_signature=[1, 0]),
        ClientMetadata("b", embedding_centroid=[1, 0], gradient_signature=[1, 0]),
        ClientMetadata("c", embedding_centroid=[-1, 0], gradient_signature=[-1, 0]),
    ]
    selected = selector.select(clients, 2, candidate_pool_size=3)
    assert selected == ["a", "c"]


def test_correlation_risk_penalty_changes_choice():
    selector = ROSSSelector(ROSSConfig(alpha=1.0, beta=0.0, gamma=0.0, delta=0.0, lambda_corr=2.0))
    clients = [
        ClientMetadata("a", availability_score=1.0, recovery_probability=1.0),
        ClientMetadata("b", availability_score=1.0, recovery_probability=1.0, raw={"correlation": {"a": 1.0}}),
        ClientMetadata("c", availability_score=0.8, recovery_probability=1.0),
    ]
    assert selector.select(clients, 2, candidate_pool_size=3) == ["a", "c"]


def test_missing_embeddings_and_gradients_use_fallbacks():
    selector = ROSSSelector(ROSSConfig())
    client = ClientMetadata("missing", label_distribution={1: 1.0})
    score = selector.marginal_score(client, [])
    assert score["embedding_diversity"] == 1.0
    assert score["gradient_novelty"] == 0.5
    assert isinstance(score["marginal_score"], float)
