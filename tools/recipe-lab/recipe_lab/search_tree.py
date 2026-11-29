"""Derive a read-only search tree from the ledger and completed studies.

The tree is a pure projection of the evidence bundle: the parent measurement,
the planning-space inventory of its recipe, the completed schedule cards and
optional signal evidence. It never writes to the ledger and never dispatches.
"""

from __future__ import annotations

from pathlib import Path

if __package__:
    from . import decision_summary, exposure
    from .loop_evidence import check, digest
    from .planning_space import build_space
else:
    import decision_summary
    import exposure
    from loop_evidence import check, digest
    from planning_space import build_space


SCHEMA = "recipe-lab-search-tree-v1"
FAMILIES = ("trigger", "binding", "priority", "semantic", "choice", "projection")
ORDERED = {
    "trigger": True,
    "binding": False,
    "priority": True,
    "semantic": True,
    "choice": False,
    "projection": True,
}
# Design A1: an elapsed-only advance is worth at most one unit at this fraction.
REWARD_THETA = 0.10


def _loop():
    if __package__:
        from . import loop
    else:
        import loop
    return loop


def _number(value):
    return str(value) if isinstance(value, int) else repr(float(value))


def _lane(inventory, name):
    return next(
        (lane for lane in inventory.get("decisions") or [] if lane["name"] == name),
        {},
    )


def _direction(models, strong, fast):
    if not models:
        return "ambiguous"
    if models[0] == fast:
        return "toward_fast"
    if models[0] == strong:
        return "toward_strong"
    return "ambiguous"


def _evidence_card(path):
    raw = Path(path).read_bytes()
    return {"path": str(Path(path).resolve()), "card_sha256": digest(raw)}


def _class(payload):
    return {
        "class_id": payload["class_id"],
        "family": payload["family"],
        "representative": payload["representative"],
        "ordered": ORDERED[payload["family"]],
        "direction": payload["direction"],
        "editable": payload["editable"],
        "source": payload["source"],
        "changed_requests": None,
        "exposure_seconds": None,
        "trials": [],
        "n": 0,
        "reward_sum": 0.0,
        "reward_mean": None,
        "reward_max": None,
    }


def _inventory_classes(inventory, strong, fast):
    """Declared classes and the report-only targets of this parent."""
    classes, excluded, families = [], [], {}

    def add(family, items):
        bucket = families.setdefault(
            family,
            {
                "family": family,
                "ordered": ORDERED[family],
                "editable": False,
                "classes": [],
                "reason": None,
            },
        )
        bucket["classes"].extend(item["class_id"] for item in items)
        bucket["editable"] = bucket["editable"] or any(
            item["editable"] for item in items
        )
        classes.extend(items)

    trigger = []
    families["trigger"] = {
        "family": "trigger",
        "ordered": True,
        "editable": False,
        "classes": [],
        "reason": None,
    }
    late = inventory["families"]["trigger"]["late_tool_results"]
    if late.get("parent_compatible"):
        trigger.append(
            _class(
                {
                    "class_id": "handoff:late_tool_results",
                    "family": "trigger",
                    "representative": "declared",
                    "direction": "toward_fast",
                    "editable": True,
                    "source": "decision.plugins.request_params",
                }
            )
        )
    window = inventory["families"]["trigger"]["tool_result_window_upper"]
    for item in window.get("targets") or []:
        lower, upper = item["current_lower"], item["current_upper"]
        trigger.append(
            _class(
                {
                    "class_id": f"window:{_number(lower)}:"
                    + ("open" if upper is None else _number(upper)),
                    "family": "trigger",
                    "representative": upper,
                    "direction": "ambiguous",
                    "editable": item["editable"],
                    "source": item.get("decision", "decision.rules"),
                }
            )
        )
    add("trigger", trigger)
    families["trigger"]["reason"] = window.get("reason")
    families["trigger"]["editable"] = any(item["editable"] for item in trigger)

    binding = []
    for item in inventory["families"]["binding"]["first_tool_model"]["targets"]:
        for model in item.get("allowed_models") or []:
            if model == item.get("current_model"):
                continue
            binding.append(
                _class(
                    {
                        "class_id": f"first_tool:{item['decision']}:{model}",
                        "family": "binding",
                        "representative": model,
                        "direction": _direction([model], strong, fast),
                        "editable": item["editable"],
                        "source": item["decision"],
                    }
                )
            )
    add("binding", binding)

    priority = []
    for item in inventory["decision_priorities"]:
        models = _lane(inventory, item["decision"]).get("models") or []
        for value in item.get("classes") or []:
            priority.append(
                _class(
                    {
                        "class_id": f"priority:{item['decision']}:"
                        f"{_number(value['priority'])}",
                        "family": "priority",
                        "representative": value["priority"],
                        "direction": _direction(models, strong, fast),
                        "editable": item["editable"],
                        "source": item["decision"],
                    }
                )
            )
    add("priority", priority)

    choice = []
    for item in inventory["choice_labels"]:
        models = _lane(inventory, item["decision"]).get("models") or []
        for label in item.get("classes") or []:
            choice.append(
                _class(
                    {
                        "class_id": f"choice:{item['decision']}:{item['signal']}:{label}",
                        "family": "choice",
                        "representative": label,
                        "direction": _direction(models, strong, fast),
                        "editable": item["editable"],
                        "source": item["decision"],
                    }
                )
            )
    add("choice", choice)

    projection = []
    for item in inventory["projection_boundaries"]:
        for value in item.get("classes") or []:
            projection.append(
                _class(
                    {
                        "class_id": f"projection:{item['mapping']}:{_number(value)}",
                        "family": "projection",
                        "representative": value,
                        "direction": "ambiguous",
                        "editable": item["editable"],
                        "source": item["mapping"],
                    }
                )
            )
    add("projection", projection)

    semantic = []
    for item in inventory.get("semantic_thresholds") or []:
        entry = _class(
            {
                "class_id": f"semantic:{item['signal']}:{item['shape']}",
                "family": "semantic",
                "representative": item["before"],
                "direction": (
                    "toward_fast" if item["shape"] == "ordered_fallback" else "ambiguous"
                ),
                "editable": bool(item.get("editable")),
                "source": item.get("decision", item.get("primary", "signals.systemone")),
            }
        )
        if entry["editable"]:
            semantic.append(entry)
        else:
            entry["reason"] = item.get("reason")
            excluded.append(entry)
    add("semantic", semantic)

    family_list = []
    for name in FAMILIES:
        family = families[name]
        if not family["classes"]:
            if name == "semantic" and excluded:
                family["reason"] = "direct predicates are report-only on this parent"
            else:
                family["reason"] = family.get("reason") or (
                    "no declared classes on this parent"
                )
        family_list.append(family)
    return classes, excluded, family_list


def _study_predicate(action):
    predicate = action.get("predicate") if isinstance(action, dict) else None
    if isinstance(predicate, dict):
        return predicate
    if isinstance(action, dict) and {"lower", "after_upper"} <= set(action):
        return {
            "feature": "tool_results",
            "lower": action["lower"],
            "upper": action["after_upper"],
        }
    return {}


def _locate(predicate):
    feature = predicate.get("feature")
    if feature == "tool_results":
        lower, upper = predicate.get("lower"), predicate.get("upper")
        return (
            "trigger",
            f"window:{_number(lower)}:"
            + ("open" if upper is None else _number(upper)),
        )
    if feature == "semantic_depth":
        shape = (
            "ordered_fallback"
            if "bindings" in predicate
            else "direct_predicate"
        )
        return "semantic", f"semantic:{predicate.get('signal')}:{shape}"
    return None, None


def _reward(summary, parent):
    status = summary["decision"]
    if status == "revise":
        return 0.0
    if status == "drop":
        return -1.0
    if status != "advance":
        return None
    gains, saved = 0, 0.0
    for stats in (summary.get("by_task") or {}).values():
        attempts = stats.get("attempts") or []
        gains += sum(
            1
            for row in attempts
            if row.get("role") == "candidate" and row.get("strict") is True
        ) - sum(
            1
            for row in attempts
            if row.get("role") == "baseline" and row.get("strict") is True
        )
        paired = stats.get("paired") or {}
        saved += paired.get("joint_seconds_saved") or 0.0
    if gains > 0:
        return 1.0
    total = sum(
        float(parent["cases"][task]["seconds"])
        for task in (summary["guard_task"], summary["target_task"])
        if task in parent["cases"]
    )
    if saved > 0 and total > 0:
        return round(min(1.0, saved / (REWARD_THETA * total)), 6)
    return 0.0


def _explanation(summary):
    status, reason = summary["decision"], summary.get("reason") or ""
    if status == "drop":
        if "guard" in reason:
            return "guard_regression"
        if "target" in reason:
            return "target_regression"
    if status == "defer":
        for prefix, name in (
            ("no observed target predicate change", "no_observed_change"),
            ("episode budget exhausted", "budget_exhausted"),
            ("fresh guard baseline", "guard_not_reproduced"),
            ("opposite paired quality outcomes", "unstable_pairs"),
        ):
            if reason.startswith(prefix):
                return name
    return "other" if status in ("drop", "defer") else None


def _seconds_saved(summary):
    return round(
        sum(
            (stats.get("paired") or {}).get("joint_seconds_saved") or 0.0
            for stats in (summary.get("by_task") or {}).values()
        ),
        6,
    )


def _study(summary):
    status = summary["decision"]
    counted = status in ("advance", "revise", "drop")
    cost = summary.get("cost") or {}
    return {
        "study": summary["study"],
        "card_sha256": summary["card_sha256"],
        "decision": status,
        "complete": bool(summary["complete"]),
        "counted": counted,
        "order": None,
        "reward": None,
        "guard_task": summary["guard_task"],
        "target_task": summary["target_task"],
        "candidate_sha256": summary["candidate_sha256"],
        "reflection": {
            "predicted_change": summary["prediction"],
            "hypotheses": summary["hypotheses"],
            "observed_change": {
                "spent_episodes": cost.get("spent_episodes"),
                "invalid_attempts": cost.get("invalid_attempts"),
                "seconds_saved": _seconds_saved(summary),
            },
            "outcome": {"decision": status, "reason": summary.get("reason")},
            "explanation_class": _explanation(summary),
            "rules_out": None,
            "reopen_if": summary.get("reopen_when"),
        },
    }


def _aggregate(node):
    counted = [study for study in node["trials"] if study["counted"]]
    rewards = [study["reward"] for study in counted if study["reward"] is not None]
    node["n"] = len(counted)
    node["reward_sum"] = round(sum(rewards), 6)
    node["reward_mean"] = round(sum(rewards) / len(rewards), 6) if rewards else None
    node["reward_max"] = max(rewards) if rewards else None


def build(ledger, parent_id, *, fast, cards=(), signal_evidence=None, headroom=None):
    """Project the evidence bundle into one deterministic search tree."""
    loop = _loop()
    parent = ledger.measure(parent_id)
    check(parent["split"] == "dev", "search trees require a development parent")
    loop.verify(parent)
    paths = [Path(path) for path in cards]
    loop.check_visible([parent], loop.released_assignments(ledger, paths))
    doc = loop.baseline_config(parent)
    public, strong = parent["public_model"], parent["strong_model"]
    space = build_space(doc, public_model=public, strong=strong, fast=fast)
    inventory = space["inventory"]
    classes, excluded, families = _inventory_classes(inventory, strong, fast)
    by_id = {item["class_id"]: item for item in classes}
    studies, unmatched = [], []
    order = 0

    for path in paths:
        summary = decision_summary.summarize(ledger, path)
        check(summary["complete"], f"incomplete schedule card: {path}")
        study = _study(summary)
        study["order"] = order
        order += 1
        family, class_id = _locate(_study_predicate(summary.get("action") or {}))
        if family is None:
            study["family"] = None
            study["class_id"] = None
            study["unmatched_reason"] = "unrecognized edit action"
            unmatched.append(study)
            continue
        study["family"] = family
        study["class_id"] = class_id
        study["reward"] = _reward(summary, parent)
        node = by_id.get(class_id)
        if node is None:
            representative = (
                summary.get("action", {}).get("after_upper")
                if family == "trigger"
                else summary.get("action", {}).get("predicate", {}).get("after")
            )
            node = _class(
                {
                    "class_id": class_id,
                    "family": family,
                    "representative": representative,
                    "direction": "toward_fast",
                    "editable": True,
                    "source": f"study:{summary['study']}",
                }
            )
            classes.append(node)
            by_id[class_id] = node
            next(
                family_node
                for family_node in families
                if family_node["family"] == family
            )["classes"].append(class_id)
        node["trials"].append(study)
        studies.append(study)

    if signal_evidence is not None:
        result = exposure.annotate(
            doc,
            space,
            signal_evidence,
            public=public,
            strong=strong,
            fast=fast,
            base_sha=parent["config_sha256"],
        )
        for entry in result["entries"]:
            name = entry["family"]
            if name == "decision_priority":
                class_id = f"priority:{entry['decision']}:{_number(entry['class'])}"
            elif name == "choice_label":
                class_id = (
                    f"choice:{entry['decision']}:{entry['signal']}:{entry['class']}"
                )
            elif name == "projection_boundary":
                class_id = f"projection:{entry['mapping']}:{_number(entry['class'])}"
            else:
                class_id = f"first_tool:{entry['decision']}:{entry['class']}"
            if class_id in by_id:
                by_id[class_id]["changed_requests"] = entry.get("changed_requests")
        packet_sha = result["packet_sha256"]
        exposure_summary = {
            key: result[key]
            for key in (
                "rows",
                "evaluated_requests",
                "parent_mismatches",
                "unknown_conditions",
            )
        }
    else:
        result, packet_sha, exposure_summary = None, None, None

    for node in classes:
        _aggregate(node)
    for family in families:
        nodes = [by_id[class_id] for class_id in family["classes"]]
        family["n"] = sum(node["n"] for node in nodes)
        family["reward_sum"] = round(sum(node["reward_sum"] for node in nodes), 6)
        family["reward_mean"] = (
            round(family["reward_sum"] / family["n"], 6) if family["n"] else None
        )
        family["classes"] = nodes
        if not nodes:
            family["reason"] = family.get("reason") or (
                "direct predicates are report-only on this parent"
                if family["family"] == "semantic" and excluded
                else "no declared classes on this parent"
            )
    counted = [study for study in studies if study["counted"]]
    root_rewards = [study["reward"] for study in counted if study["reward"] is not None]
    root = {
        "node_id": f"root:{parent['config_sha256']}",
        "record_id": parent_id,
        "config_sha256": parent["config_sha256"],
        "public_model": public,
        "strong": strong,
        "fast": fast,
        "recipe": parent["recipe"],
        "stats": {
            "n": len(counted),
            "reward_sum": round(sum(root_rewards), 6),
            "reward_mean": (
                round(sum(root_rewards) / len(root_rewards), 6)
                if root_rewards
                else None
            ),
            "reward_max": max(root_rewards) if root_rewards else None,
        },
        "families": sorted(families, key=lambda item: FAMILIES.index(item["family"])),
        "excluded_classes": sorted(excluded, key=lambda item: item["class_id"]),
        "unmatched_studies": sorted(unmatched, key=lambda item: item["study"]),
    }
    return {
        "schema": SCHEMA,
        "parent": {
            "record_id": parent_id,
            "config_sha256": parent["config_sha256"],
            "public_model": public,
            "strong": strong,
            "fast": fast,
        },
        "evidence": {
            "ledger": str(ledger.path.resolve()),
            "through": parent_id,
            "cards": [_evidence_card(path) for path in paths],
            "signal_evidence_sha256": packet_sha,
            "headroom_sha256": (
                digest(Path(headroom).read_bytes()) if headroom is not None else None
            ),
            "exposure": exposure_summary,
        },
        "root": root,
    }
