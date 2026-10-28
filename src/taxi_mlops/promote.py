from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str


def decide(
    challenger_wape: float,
    baseline_wape: float,
    champion_wape: float | None = None,
    champion_version: str | None = None,
    git_dirty: str = "false",
    champion_saw_month: bool = False,
    month: str = "",
) -> Decision:
    """The promotion rule. Checks run in order; the first one that fails rejects the challenger."""
    if git_dirty != "false":
        return Decision(False, f"the code that trained it wasn't committed (git_dirty={git_dirty}), "
                               "so nobody could say exactly which code built it")
    if champion_saw_month:
        return Decision(False, f"the champion (version {champion_version}) was trained on {month}, "
                               f"so comparing them on {month} wouldn't be fair")
    if challenger_wape >= baseline_wape:
        return Decision(False, f"its error ({challenger_wape:.3f}) doesn't beat the baseline's ({baseline_wape:.3f})")
    if champion_wape is None:
        return Decision(True, f"first model, and it beats the baseline ({challenger_wape:.3f} vs {baseline_wape:.3f})")
    if challenger_wape < champion_wape:
        return Decision(True, f"beats the champion (version {champion_version}): {challenger_wape:.3f} vs "
                              f"{champion_wape:.3f}, and the baseline's {baseline_wape:.3f}")
    return Decision(False, f"not better than the champion (version {champion_version}): "
                           f"{challenger_wape:.3f} vs {champion_wape:.3f}")
