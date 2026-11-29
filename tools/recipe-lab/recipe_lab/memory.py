"""Select the context an agent should see, instead of the whole ledger."""

from __future__ import annotations

SCHEMA = "recipe-lab-selective-memory-v1"
WINDOW = 6


def _studies(tree):
    rows = [
        study
        for family in tree["root"]["families"]
        for item in family["classes"]
        for study in item["trials"]
    ]
    rows.extend(tree["root"]["unmatched_studies"])
    return sorted(rows, key=lambda item: item["order"])


def _similar(left, right):
    if left is None or right is None:
        return 0.0
    if left["class_id"] == right["class_id"]:
        return 1.0
    if left["family"] == right["family"]:
        return 0.5
    return 0.0


def _pareto(studies, reference):
    scored = [study for study in studies if study["reward"] is not None]
    result = []
    for study in scored:
        similarity = _similar(study, reference)
        dominated = any(
            other is not study
            and _similar(other, reference) >= similarity
            and other["reward"] >= study["reward"]
            and (
                _similar(other, reference) > similarity
                or other["reward"] > study["reward"]
            )
            for other in scored
        )
        if not dominated:
            result.append(
                {
                    "study": study["study"],
                    "family": study["family"],
                    "class_id": study["class_id"],
                    "similarity": similarity,
                    "reward": study["reward"],
                }
            )
    return sorted(result, key=lambda item: (-item["reward"], item["study"]))


def selective(tree, *, window=WINDOW):
    """Return ancestors, the global Pareto front and the recent reflections."""
    studies = _studies(tree)
    counted = [study for study in studies if study["counted"]]
    reference = counted[-1] if counted else None
    ancestors = [
        {
            "level": "root",
            "node_id": tree["root"]["node_id"],
            "config_sha256": tree["root"]["config_sha256"],
        }
    ]
    if reference is not None:
        ancestors.append({"level": "family", "family": reference["family"]})
        ancestors.append({"level": "class", "class_id": reference["class_id"]})
        ancestors.extend(
            {"level": "study", "study": study["study"]}
            for study in studies
            if study["class_id"] == reference["class_id"]
        )
    recent = [
        {
            "study": study["study"],
            "family": study["family"],
            "class_id": study["class_id"],
            "decision": study["decision"],
            "reward": study["reward"],
            "reflection": study["reflection"],
        }
        for study in studies[-window:]
    ]
    return {
        "schema": SCHEMA,
        "window": window,
        "reference": (
            {
                "family": reference["family"],
                "class_id": reference["class_id"],
                "study": reference["study"],
            }
            if reference is not None
            else None
        ),
        "ancestors": ancestors,
        "pareto": _pareto(studies, reference),
        "recent": recent,
    }
