"""Load the YAML configs. Values are plain dicts; ``get`` reads dotted paths and fails loudly.

Under ``LIFT_PROFILE`` (lift.paths) ``project`` is configs/project.yaml with configs/profiles/{name}.yaml
laid over it, and ``variants`` is the profile's own registry. The other configs are shared, so a second
model is trained, judged and read under the study's own settings.
"""

from __future__ import annotations

import copy
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from lift import paths
from lift.io import sha256_obj
from lift.paths import CONFIG_DIR

_MISSING = object()
# A profile's registry before anything is registered: the unmodified model.
EMPTY_REGISTRY = ("# Registry of a second model's variants (LIFT_PROFILE, decision 163). Written by lift; "
                  "synced, not\n# committed. The entries are read as those of configs/variants.yaml.\n"
                  "variants:\n  - name: stock\n    method: stock\n")


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def _laid_over(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        both = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = _laid_over(out[key], value) if both else copy.deepcopy(value)
    return out


@cache
def load(name: str = "project") -> dict:
    """Load ``configs/{name}.yaml``. Cached: configs do not change inside a run."""
    profile = paths.profile()
    if profile is not None and name == "variants":
        path = paths.registry_path()
        return _read(path) if path.is_file() else yaml.safe_load(EMPTY_REGISTRY)
    data = _read(CONFIG_DIR / f"{name}.yaml")
    if profile is not None and name == "project":
        data = _laid_over(data, _read(paths.profile_path(profile)))
    return data


def get(dotted: str, default: Any = _MISSING, *, name: str = "project") -> Any:
    """``get("generation.max_new_tokens")`` -> 256. Raises KeyError unless a default is given."""
    node: Any = load(name)
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif default is not _MISSING:
            return default
        else:
            raise KeyError(f"{name}.yaml has no '{dotted}' (stopped at '{part}')")
    return node


def digest(*names: str) -> str:
    """Digest of the named configs, recorded in every run manifest."""
    names = names or ("project", "train", "repairs")
    return sha256_obj({n: load(n) for n in names})


def rubric(path: str) -> str:
    """Read a frozen judge rubric (path relative to the repo root)."""
    return (CONFIG_DIR.parent / Path(path)).read_text(encoding="utf-8")
