"""Offline tests. No saved checkpoints or server required."""
import io
import json
import sys
from graphlib import TopologicalSorter
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import audit, llm_guard, model


@pytest.fixture
def boxes():
    # A contains B. C is separated from A only on y. D touches A on x.
    lo = torch.tensor([[0., 0.], [1., 1.], [1., 5.], [4., 1.], [3., 2.]])
    hi = torch.tensor([[4., 4.], [2., 2.], [2., 6.], [5., 2.], [5., 3.]])
    return lo, hi


def test_containment_loss(boxes):
    assert model.containment_loss(*boxes, [1], [0]).item() == 0
    assert model.containment_loss(*boxes, [0], [1]).item() == 6
    assert model.containment_loss(*boxes, [4], [0]).item() == 1


def test_disjoint_debias_loss(boxes):
    assert model.disjoint_debias_loss(*boxes, [0], [2]).item() == 0
    assert model.disjoint_debias_loss(*boxes, [2], [0], margin=1.25).item() == 0.25
    assert model.disjoint_debias_loss(*boxes, [0], [3]).item() == pytest.approx(0.05)
    assert model.disjoint_debias_loss(*boxes, [0], [1]).item() > 0


def test_gradients_and_positive_widths():
    torch.manual_seed(42)
    module = model.NeurosymbolicBoxModel(2, 3)
    lo, hi = module()
    assert torch.all(hi > lo)
    loss = model.containment_loss(lo, hi, [0], [1])
    loss = loss + model.disjoint_debias_loss(lo, hi, [1], [0], margin=10)
    loss.backward()
    for parameter in module.parameters():
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


def test_audit_geometry(boxes):
    a, b = [1, 0, 0, 2, 3, 4], [0, 1, 0, 0, 0, 0]
    assert audit.is_contained(*boxes, a, b).tolist() == [True, False, True, False, False, False]
    assert audit.is_disjoint(*boxes, a, b).tolist() == [False, False, False, True, False, False]
    rules = {"subclass_of": [["B", "A"], ["E", "A"]],
             "disjoint_with": [["A", "C"], ["A", "D"], ["B", "C"], ["B", "D"]],
             "held_out_transitive": [["C", "A"]]}
    assert audit.evaluate(*boxes, rules, model.vocabulary(rules)) == {
        "Containment Consistency (%)": 50.0,
        "Disjoint Faithfulness (%)": 75.0,
        "Held-Out Multi-Hop Accuracy (%)": 0.0,
    }


def test_benchmark_consistency_and_split():
    rules = model.load_rules()
    edges = {tuple(p) for p in rules["subclass_of"]}
    disjoint = {frozenset(p) for p in rules["disjoint_with"]}
    held = {tuple(p) for p in rules["held_out_transitive"]}
    assert len(edges) == len(rules["subclass_of"])
    assert len(disjoint) == len(rules["disjoint_with"])
    assert len(edges) + len(disjoint) >= 80
    assert 15 <= len(held) == len(rules["held_out_transitive"]) <= 20
    assert edges.isdisjoint(held)
    parents = {name: set() for name in model.vocabulary(rules)}
    for child, parent in edges:
        parents[child].add(parent)
    ancestors = {}
    for name in TopologicalSorter(parents).static_order():
        closure = {name}.union(*(ancestors[p] for p in parents[name]))
        assert not any(pair <= closure for pair in disjoint)
        ancestors[name] = closure
    for child, ancestor in held:
        assert child != ancestor and ancestor in ancestors[child]


def test_question_split_and_parsing():
    rules = model.load_rules()
    queries = llm_guard.generate_queries(rules)
    assert queries == llm_guard.generate_queries(rules)
    assert len(queries) == len({(a, b) for a, b, _ in queries}) == 25
    assert sum([a, b] in rules["held_out_transitive"] for a, b, _ in queries) == 8
    assert sum(label for _, _, label in queries) == 13
    assert llm_guard.parse_answer(" YES. ") is True
    assert llm_guard.parse_answer("no") is False
    assert llm_guard.parse_answer("yes or no") is None


def test_guard_uses_only_geometry(boxes):
    guard = llm_guard.guard_answer
    assert guard(False, *boxes, 1, 0) == (True, "CAUGHT_BY_SYMBOLIC_BOX")
    assert guard(True, *boxes, 2, 0) == (False, "CAUGHT_BY_SYMBOLIC_BOX")
    assert guard(True, *boxes, 4, 0) == (True, "BOX_ABSTAINS")
    assert guard(False, *boxes, 3, 0) == (False, "BOX_ABSTAINS")
    assert guard(None, *boxes, 1, 0) == (None, "INVALID_RESPONSE")
    assert guard(True, *boxes, 1, 0) == (True, "AGREES")


def test_local_chat_request(monkeypatch):
    rules = model.load_rules()
    system = llm_guard.context(rules)
    for a, b in rules["held_out_transitive"]:
        assert f"{a} < {b}" not in system.splitlines()

    def emulate_server(request, timeout):
        assert request.full_url == "http://localhost:1234/v1/chat/completions"
        assert request.get_method() == "POST" and timeout > 0
        body = json.loads(request.data)
        assert body["model"] == "mistral-7b-instruct"
        assert body["messages"] == [
            {"role": "system", "content": system},
            {"role": "user", "content": "Is every PortCity a Settlement?"},
        ]
        return io.BytesIO(b'{"choices":[{"message":{"content":"Yes."}}]}')

    monkeypatch.setattr(llm_guard, "urlopen", emulate_server)
    reply = llm_guard.ask_local(system, "Is every PortCity a Settlement?", "mistral-7b-instruct")
    assert llm_guard.parse_answer(reply) is True
