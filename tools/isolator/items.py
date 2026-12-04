"""An item's own flags for a run of ours on it (stream.py's items; standard library only, for the tools that run
under the system's python)."""


def ours_flags(meta: dict) -> list[str]:
    """isolator-stream's flags for a run of ours on an item (its item.json): the item's history, frames a step and
    phase, whatever the runtime's defaults."""
    flags = ["--history", meta.get("history", "bf16"), "--frames", str(meta.get("block", 2))]
    return flags + (["--shifted"] if meta.get("shifted") else [])
