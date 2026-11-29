"""Rule replay routes recorded evidence and never reads an unknown as false."""

import copy

from recipe_lab import rule_replay

RECIPE = {
    "name": "balance",
    "strategy": "priority",
    "signals": {
        "systemone": [
            {"name": "task", "question": {"type": "choice"}},
            {
                "name": "tool_use",
                "question": {"type": "noul"},
                "predicate": {"gte": 0.4},
            },
            {
                "name": "difficulty",
                "question": {"type": "score"},
                "predicate": {"gte": 3},
            },
        ],
        "conversation": [{"name": "tool_loop"}],
    },
    "decisions": [
        {
            "name": "agentic",
            "priority": 700,
            "modelRefs": [{"model": "glm"}],
            "rules": {
                "operator": "OR",
                "conditions": [
                    {"type": "conversation", "name": "tool_loop"},
                    {"type": "systemone", "name": "tool_use"},
                ],
            },
        },
        {
            "name": "facts",
            "priority": 600,
            "modelRefs": [{"model": "qwen"}],
            "rules": {
                "operator": "OR",
                "conditions": [{"type": "systemone", "name": "task", "label": "facts"}],
            },
        },
        {
            "name": "code",
            "priority": 450,
            "modelRefs": [{"model": "glm"}],
            "rules": {
                "operator": "AND",
                "conditions": [
                    {"type": "systemone", "name": "task", "label": "code"},
                    {
                        "operator": "OR",
                        "conditions": [
                            {"type": "projection", "name": "effort_high"},
                            {"type": "projection", "name": "effort_medium"},
                        ],
                    },
                ],
            },
        },
        {"name": "fast", "priority": 100, "modelRefs": [{"model": "qwen"}]},
    ],
}


def row(request_id="r1", **overrides):
    base = {
        "request_id": request_id,
        "duration_ms": 1000,
        "signals": {},
        "signal_values": {},
        "projections": [],
    }
    base.update(overrides)
    return base


def test_priority_order_and_choice_label():
    evidence = row(
        signal_values={"systemone:task:code": 0.8},
        projections=["effort_high"],
    )
    assert rule_replay.select(RECIPE, evidence)["name"] == "code"


def test_choice_label_needs_the_projection_guard():
    evidence = row(signal_values={"systemone:task:code": 0.8})
    assert rule_replay.select(RECIPE, evidence)["name"] == "fast"


def test_bare_noul_uses_the_declared_predicate():
    evidence = row(signal_values={"systemone:tool_use": 0.9})
    assert rule_replay.select(RECIPE, evidence)["name"] == "agentic"
    quiet = row(signal_values={"systemone:tool_use": 0.1})
    assert rule_replay.select(RECIPE, quiet)["name"] == "fast"


def test_unknown_leaf_does_not_match_but_is_counted():
    packet = rule_replay.replay(RECIPE, [row()])
    assert packet["rows"][0]["decision"] == "fast"
    # A missing conversation list is an observed non-match; a missing decision
    # model answer is undecidable and must be counted.
    assert packet["unknown_conditions"] == {
        "systemone:task": 2,
        "systemone:tool_use": 1,
    }


def test_unknown_leaf_does_not_block_a_true_sibling_in_or():
    evidence = row(signals={"conversation": ["tool_loop"]})
    assert rule_replay.select(RECIPE, evidence)["name"] == "agentic"


def test_signature_lists_only_changed_rows():
    changed = copy.deepcopy(RECIPE)
    changed["decisions"][2]["rules"]["conditions"][0]["label"] = "stem"
    rows = [
        row(
            "r1",
            signal_values={"systemone:task:code": 0.8},
            projections=["effort_high"],
        ),
        row("r2", signal_values={"systemone:task:facts": 0.7}),
    ]
    diff = rule_replay.signature(RECIPE, changed, rows)
    assert [item["request_id"] for item in diff] == ["r1"]
    assert diff[0]["before"] == "code"
    assert diff[0]["after"] == "fast"
