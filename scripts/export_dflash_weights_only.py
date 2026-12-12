"""Export weights-only inference checkpoints from DFlash training_state.pt files.

Drops optimizer / scheduler states (cutting ~3.3 GiB files to ~482 MiB for fast
remote transfer) while preserving all model weights and Sparrow metadata such
as ``dflash_hidden_state_metadata``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

_DROP_KEYS = {
    "optimizer",
    "optimizer_state_dict",
    "replicated_optimizer_state",
    "lr_scheduler",
    "scheduler",
    "scaler",
    "grad_scaler",
}


def strip_optimizer_from_state(state: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of training state excluding optimizer/scheduler entries."""
    if not isinstance(state, dict):
        raise TypeError(f"Expected dict state, got {type(state)!r}")
    return {k: v for k, v in state.items() if k not in _DROP_KEYS}


def export_weights_only(src: Path, dst: Path) -> dict[str, Any]:
    """Load ``src`` training state, strip optimizer entries, and write to ``dst``."""
    raw = torch.load(src, map_location="cpu", weights_only=False)
    slim = strip_optimizer_from_state(raw)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(slim, tmp)
    tmp.replace(dst)
    return {
        "src": str(src),
        "dst": str(dst),
        "src_bytes": src.stat().st_size,
        "dst_bytes": dst.stat().st_size,
        "kept_keys": sorted(slim.keys()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    info = export_weights_only(args.src, args.dst)
    print(f"Exported {info['src']} ({info['src_bytes']/1e6:.1f} MB) -> {info['dst']} ({info['dst_bytes']/1e6:.1f} MB); keys={info['kept_keys']}")


if __name__ == "__main__":
    main()
