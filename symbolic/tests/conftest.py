#!/usr/bin/env python3

"""Lets the log-parsing tests run without poke-env, poke-engine or laplace installed: any
that's missing is replaced by a stub. With the real packages nothing is stubbed."""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "src" / "legacy"))  # grade.py
import paths  

_MODULES = {
    "poke_env": ["poke_env", "poke_env.battle", "poke_env.battle.effect", "poke_env.battle.field",
                 "poke_env.data", "poke_env.stats", "poke_env.teambuilder"],
    "poke_engine": ["poke_engine"],
}


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name=f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


for root, names in _MODULES.items():
    if importlib.util.find_spec(root) is None:
        for name in names:
            sys.modules[name] = _Stub(name)

if isinstance(sys.modules.get("poke_env.data"), _Stub):
    # poke-env's own definition
    sys.modules["poke_env.data"].to_id_str = lambda s: "".join(c for c in s if c.isalnum()).lower()
if isinstance(sys.modules.get("laplace.agent.poke_engine_adapter"), _Stub):
    sys.modules["laplace.agent.poke_engine_adapter"]._CHOICE_ITEMS = (
        "choiceband", "choicespecs", "choicescarf")


def real_packages():
    return not any(isinstance(sys.modules.get(root), _Stub) for root in _MODULES)
