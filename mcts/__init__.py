"""Compatibility exports for the training entrypoint."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_ROOT_MCTS_PATH = Path(__file__).resolve().parent.parent / "mcts.py"
_SPEC = importlib.util.spec_from_file_location("mini_alpha_zero_root_mcts", _ROOT_MCTS_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Could not load MCTS module from {_ROOT_MCTS_PATH}")

_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

MCTS = _MODULE.MCTS

__all__ = ["MCTS"]
