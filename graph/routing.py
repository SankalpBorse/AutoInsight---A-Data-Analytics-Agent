def route_after_decision(state: dict) -> str:
    decision = state.get("decision_report", {})
    if not decision.get("prompt_answerable", True) or not decision.get("system_can_handle", True):
        return "stop"
    next_node = decision.get("next_node", "stop")
    if next_node == "profiling":
        return "cleaning"
    return next_node
