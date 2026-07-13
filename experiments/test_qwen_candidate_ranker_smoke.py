from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_eval_qwen_candidate_ranker as qwen_ranker
from train_eval_candidate_ranker import Candidate, State


def _synthetic_state() -> State:
    base_prompt = {"point": [16, 16]}
    candidates = [
        Candidate("keep", base_prompt, 0.0, 0.5, 98, "keep_synthetic"),
        Candidate(
            "add_pos_point",
            {"points": [[16, 16], [48, 32]]},
            0.2,
            0.7,
            111,
            "add_pos_point",
        ),
        Candidate(
            "add_neg_point",
            {"point": [16, 16], "negative_points": [[20, 20]]},
            -0.1,
            0.4,
            60,
            "add_neg_point",
        ),
        Candidate(
            "refine_box",
            {"box": [8, 8, 56, 56]},
            0.1,
            0.6,
            98,
            "tighten_box",
        ),
    ]
    return State(
        "synthetic",
        "synthetic_tid",
        "unknown",
        "point_center",
        "",
        "",
        np.linspace(0, 1, 196, dtype=np.float32).reshape(14, 14),
        np.pad(np.ones((32, 32), dtype=np.float32), 16),
        base_prompt,
        0.5,
        candidates,
    )


def test_candidate_render_loss_and_gate() -> None:
    state = _synthetic_state()
    for candidate in state.candidates:
        image = qwen_ranker.render_candidate_board(state, candidate, 14, 224)
        assert image.size == (450, 224)

    scores = torch.tensor([0.0, 0.08, -0.03, 0.04], requires_grad=True)
    targets = torch.tensor([0.0, 0.2, -0.1, 0.1])
    loss_args = type(
        "LossArgs",
        (),
        {
            "huber_beta": 0.05,
            "min_rank_gap": 0.005,
            "rank_temperature": 0.05,
            "choice_temperature": 0.05,
            "gain_weight": 4.0,
            "value_weight": 1.0,
            "rank_weight": 0.2,
            "policy_weight": 0.5,
        },
    )()
    loss, _details = qwen_ranker.delta_iou_objective(scores, targets, [(0, 4)], loss_args)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(scores.grad).all()

    gate_args = type(
        "GateArgs",
        (),
        {
            "gate_min": -0.05,
            "gate_max": 0.2,
            "gate_steps": 26,
            "action_gate_passes": 2,
        },
    )()
    candidate_scores = [[0.0, 0.08, -0.03, 0.04]]
    gate, metrics = qwen_ranker.tune_gain_gate([state], candidate_scores, gate_args)
    chosen = qwen_ranker.choose_with_gate(state, candidate_scores[0], gate)
    assert chosen == 1
    assert np.isclose(metrics["offline_delta"], 0.2)


if __name__ == "__main__":
    test_candidate_render_loss_and_gate()
    print("Qwen candidate-ranker smoke test passed")
