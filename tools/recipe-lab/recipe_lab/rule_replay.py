"""Replay a recipe's decision rules over recorded request evidence.

A signature is the set of requests an edit routes differently. The window
signature can read that from the wire shape alone because its edit only moves
a tool-result count. Choice, score, projection and priority edits cannot: they
need the decision model's answers per request.

This module evaluates a recipe's priority-ordered rules against one evidence
packet row. Conditions the packet cannot answer are counted, never read as
false, so a caller can tell "did not match" from "could not be decided".
"""

from __future__ import annotations

SIGNAL_LIST_KINDS = {
    "keyword": "keyword",
    "keywords": "keyword",
    "domain": "domain",
    "context": "context",
    "conversation": "conversation",
    "input_modality": "input_modality",
    "language": "language",
    "complexity": "complexity",
    "modality": "modality",
    "agent": "agent",
    "decision": "decision",
}


def signal_definition(recipe, kind, name):
    """Return the declared signal with this name, or None."""
    for signal in (recipe.get("signals") or {}).get(kind, []) or []:
        if signal.get("name") == name:
            return signal
    return None


def _systemone_score(row, name, label=None):
    values = row.get("signal_values") or {}
    key = f"systemone:{name}" if label is None else f"systemone:{name}:{label}"
    score = values.get(key)
    return score if isinstance(score, (int, float)) else None


def _gte(predicate):
    if not isinstance(predicate, dict):
        return None
    value = predicate.get("gte")
    return value if isinstance(value, (int, float)) else None


def leaf_state(recipe, row, condition, confidence):
    """Return True/False, or None when the packet cannot answer the condition."""
    kind = condition.get("type")
    name = condition.get("name")
    if not isinstance(kind, str) or not isinstance(name, str):
        return None
    if kind == "systemone":
        label = condition.get("label")
        score = _systemone_score(row, name, label)
        if score is None:
            return None
        if label is not None:
            return score >= confidence
        predicate = condition.get("predicate")
        cutoff = _gte(predicate)
        if cutoff is None:
            declared = signal_definition(recipe, "systemone", name) or {}
            cutoff = _gte(declared.get("predicate"))
        return cutoff is None or score >= cutoff
    if kind == "projection":
        return name in (row.get("projections") or [])
    key = SIGNAL_LIST_KINDS.get(kind)
    if key is None:
        return None
    return name in ((row.get("signals") or {}).get(key) or [])


def node_state(recipe, row, node, confidence, unknown):
    """Evaluate one rule node; None means an unknown leaf made it undecidable."""
    if not isinstance(node, dict):
        return None
    operator = node.get("operator")
    if operator == "NOT":
        children = node.get("conditions") or []
        if len(children) != 1:
            return None
        inner = node_state(recipe, row, children[0], confidence, unknown)
        return None if inner is None else not inner
    if operator in ("AND", "OR"):
        children = node.get("conditions") or []
        if not children:
            return None
        states = [
            node_state(recipe, row, child, confidence, unknown) for child in children
        ]
        if operator == "AND":
            if any(state is False for state in states):
                return False
            return None if any(state is None for state in states) else True
        if any(state is True for state in states):
            return True
        return None if any(state is None for state in states) else False
    if operator is not None:
        return None
    state = leaf_state(recipe, row, node, confidence)
    if state is None:
        unknown[f"{node.get('type')}:{node.get('name')}"] = (
            unknown.get(f"{node.get('type')}:{node.get('name')}", 0) + 1
        )
    return state


def select(recipe, row, confidence=0.5, unknown=None):
    """Return the first matching decision in priority order, or None."""
    decisions = recipe.get("decisions") or []
    unknown = {} if unknown is None else unknown
    ordered = sorted(
        enumerate(decisions), key=lambda item: (-item[1].get("priority", 0), item[0])
    )
    for _, decision in ordered:
        rules = decision.get("rules")
        if not rules:
            return decision
        if node_state(recipe, row, rules, confidence, unknown) is True:
            return decision
    return None


def _model(decision):
    refs = (decision or {}).get("modelRefs") or []
    first = refs[0] if refs else {}
    return first.get("model") if isinstance(first, dict) else None


def replay(recipe, rows, confidence=0.5):
    """Route every evidence row; report rows no decision and no catch-all cover."""
    unknown = {}
    routed = []
    for row in rows:
        decision = select(recipe, row, confidence, unknown)
        routed.append(
            {
                "request_id": row.get("request_id"),
                "decision": (decision or {}).get("name"),
                "model": _model(decision),
                "duration_ms": row.get("duration_ms"),
            }
        )
    return {"rows": routed, "unknown_conditions": dict(sorted(unknown.items()))}


def signature(before, after, rows, confidence=0.5):
    """Return the rows two recipes route differently, with both decisions."""
    changed = []
    for row in rows:
        old = select(before, row, confidence)
        new = select(after, row, confidence)
        old_name, new_name = (old or {}).get("name"), (new or {}).get("name")
        if old_name != new_name:
            changed.append(
                {
                    "request_id": row.get("request_id"),
                    "before": old_name,
                    "after": new_name,
                    "before_model": _model(old),
                    "after_model": _model(new),
                    "duration_ms": row.get("duration_ms"),
                }
            )
    return changed
