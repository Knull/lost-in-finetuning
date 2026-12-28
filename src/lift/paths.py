"""Where things live. Data, outputs and validation files can be moved with env vars (the Kaggle
runner puts them under /kaggle/temp/lift/, outside the /kaggle/working that notebook versions save).

The frozen split id lists always live in the repo (``data/splits``) so they are versioned in git.

``LIFT_PROFILE`` names a second model (configs/profiles/{name}.yaml, decision 163). Its outputs and its
registry then live apart from Tiny Aya's: outputs-{name}/ and outputs-{name}/registry/variants.yaml. Both
models call their unmodified weights ``stock``, so sharing a folder would mix two models under one name.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
SPLITS_DIR = REPO_ROOT / "data" / "splits"


PROFILE_ENV = "LIFT_PROFILE"
_PROFILE = re.compile(r"[a-z0-9][a-z0-9.-]*")


def _env_dir(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else default


def profiles() -> list[str]:
    return sorted(p.stem for p in (CONFIG_DIR / "profiles").glob("*.yaml"))


def profile() -> str | None:
    """The second model this process works on, or None for the study's own (Tiny Aya). An unknown name is
    refused: a typo would otherwise run, and write, as Tiny Aya."""
    name = os.environ.get(PROFILE_ENV, "").strip()
    if not name:
        return None
    if not _PROFILE.fullmatch(name) or name not in profiles():
        raise ValueError(f"{PROFILE_ENV}={name!r} is not one of configs/profiles: {', '.join(profiles())}")
    return name


def profile_path(name: str) -> Path:
    return CONFIG_DIR / "profiles" / f"{name}.yaml"


def frozen_recipe_path() -> Path:
    """configs/frozen_recipe.json: the frozen recipe ``lift select`` writes and Gate 3 commits and tags
    (lift.repair.select.write_recipe)."""
    return CONFIG_DIR / "frozen_recipe.json"


def data_dir() -> Path:
    return _env_dir("LIFT_DATA_DIR", REPO_ROOT / "data")


def output_dir() -> Path:
    base, name = _env_dir("LIFT_OUTPUT_DIR", REPO_ROOT / "outputs"), profile()
    return base if name is None else base.with_name(f"{base.name}-{name}")


def registry_path() -> Path:
    """The variant registry: configs/variants.yaml, committed. A profile's registry is an output (synced
    with its runs repo), so a second model needs no commit between its jobs."""
    return CONFIG_DIR / "variants.yaml" if profile() is None else output_dir() / "registry" / "variants.yaml"


def raw_dir() -> Path:
    """Downloaded sources (PolyRefuse clone, HF snapshots)."""
    return data_dir() / "raw"


def interim_dir() -> Path:
    """Translation caches, CuratorKIT working folders."""
    return data_dir() / "interim"


def prompts_dir() -> Path:
    """Built prompt sets: ``{set}_{lang}.jsonl`` of PromptRecord."""
    return data_dir() / "prompts"


def sft_dir() -> Path:
    """CuratorKIT exports of the adapter training candidates."""
    return data_dir() / "sft"


def generations_dir() -> Path:
    return output_dir() / "generations"


def judgements_dir() -> Path:
    return output_dir() / "judgements"


def adapters_dir() -> Path:
    return output_dir() / "adapters"


def utility_dir() -> Path:
    """UtilityVerdict files: ``utility/{judge_dir}/{variant}/utility_hi_{split}.jsonl`` (P03). Not under
    judgements/, whose files lift.sync pairs with generations as JudgementRecords."""
    return output_dir() / "utility"


def scores_dir() -> Path:
    """Per-item log-likelihood scores (P03):
    ``scores/belebele/{variant}/belebele_{lang}_{split}[-{dtype}].jsonl`` and
    ``scores/heldout_loss/{variant}/utility_hi_{split}[-{dtype}].jsonl``, ``-{dtype}`` for a precision other
    than generation.dtype (lift.models.loglik)."""
    return output_dir() / "scores"


def artifacts_dir() -> Path:
    """Repair artifacts (CAST vectors and conditions, direction tensors)."""
    return output_dir() / "artifacts"


def metrics_dir() -> Path:
    return output_dir() / "metrics"


def figures_dir() -> Path:
    return output_dir() / "figures"


def manifests_dir() -> Path:
    """One JSON per run: git sha, config digest, versions, GPU, wall time."""
    return output_dir() / "manifests"


def validation_dir() -> Path:
    """Human validation files (sheets, keys, labels). Private: gitignored, moved only by lift sync.
    ``LIFT_VALIDATION_DIR`` moves the tree, as in lift.validation (P04). A profile has its own."""
    base, name = _env_dir("LIFT_VALIDATION_DIR", REPO_ROOT / "validation"), profile()
    return base if name is None else base.with_name(f"{base.name}-{name}")


def ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
