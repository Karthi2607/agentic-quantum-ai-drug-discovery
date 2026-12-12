import backend.quantum.qaoa_optimizer as qaoa_module
from backend.quantum.qaoa_optimizer import QAOAOptimizer


def test_qaoa_empty_bitstring_uses_greedy_fallback(monkeypatch):
    optimizer = QAOAOptimizer(
        n_layers=1,
        n_steps=1,
        step_size=0.1,
        device="default.qubit",
    )

    candidates = [
        {"id": "drug_a", "score": 0.2},
        {"id": "drug_b", "score": 0.9},
        {"id": "drug_c", "score": 0.7},
    ]

    scores = [0.2, 0.9, 0.7]

    diversity_matrix = [
        [0.0, 0.3, 0.3],
        [0.3, 0.0, 0.3],
        [0.3, 0.3, 0.0],
    ]

    expected_selected = [
        candidates[1],
        candidates[2],
    ]

    def fake_greedy_fallback(candidates_arg, scores_arg, max_select):
        assert candidates_arg == candidates
        assert scores_arg == scores
        assert max_select == 2

        return {
            "method": "greedy_classical",
            "selected": expected_selected,
            "scores": [0.9, 0.7],
        }

    monkeypatch.setattr(
        optimizer,
        "_greedy_fallback",
        fake_greedy_fallback,
    )

    monkeypatch.setattr(
        qaoa_module.qml,
        "device",
        lambda *args, **kwargs: object(),
    )

    def fake_qnode(device):
        def decorator(func):
            if func.__name__ == "sample_circuit":

                def sample_wrapper(*args, **kwargs):
                    return [
                        1.0, 0.0, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0
                    ]

                return sample_wrapper

            def optimization_wrapper(*args, **kwargs):
                return 0.0

            return optimization_wrapper

        return decorator

    monkeypatch.setattr(
        qaoa_module.qml,
        "qnode",
        fake_qnode,
    )

    class FakeAdamOptimizer:
        def __init__(self, stepsize):
            self.stepsize = stepsize

        def step_and_cost(self, circuit, params):
            return params, 0.0

    monkeypatch.setattr(
        qaoa_module.qml,
        "AdamOptimizer",
        FakeAdamOptimizer,
    )

    result = optimizer._run_qaoa(
        candidates,
        scores,
        diversity_matrix,
        max_select=2,
    )

    assert result["bitstring"] == "000"
    assert result["method"] == "QAOA_empty_bitstring_fallback"
    assert result["selected"] == expected_selected
    assert result["selected_indices"] == []
    assert result["n_qubits"] == 3
    assert result["n_layers"] == 1
    assert result["optimisation_steps"] == 1