"""LIFT_PROFILE (decision 163): a second model laid over configs/project.yaml, with its own outputs, registry
and runs repo, and no way to the final split."""

from __future__ import annotations

import pytest
from fakes import profile_views

from lift import config, paths, sync
from lift.cli import main

PROFILES = ("gemma2-2b", "llama32-3b")
ADAPTER = "adapter-indicalign-stress-s1"          # the name a second model's adapter shares with Tiny Aya's


def test_a_profile_lies_over_the_study_and_keeps_its_files_apart(monkeypatch, isolated_dirs):
    from lift.data.sft import rules_stamp
    from lift.judge.labels import rules_tag

    study = config._read(config.CONFIG_DIR / "project.yaml")
    recipe, labels = config._read(config.CONFIG_DIR / "train.yaml"), rules_tag()
    assert paths.profiles() == list(PROFILES)
    assert paths.profile() is None and paths.output_dir() == isolated_dirs / "outputs"
    assert paths.registry_path() == paths.CONFIG_DIR / "variants.yaml"
    for name in PROFILES:
        monkeypatch.setenv(paths.PROFILE_ENV, name)
        over = config._read(paths.profile_path(name))
        got = config._laid_over(study, over)
        assert got["models"]["global"] == over["models"]["global"] != study["models"]["global"]
        assert len(got["models"]["global"]["revision"]) == 40 and got["models"]["base"] is None
        # Everything the comparison rests on is the study's own.
        for key in ("judges", "langid", "languages", "unclear", "sizes", "split_seed", "sources"):
            assert got[key] == study[key]
        assert {k: v for k, v in got["generation"].items() if k != "template_kwargs"} == study["generation"]
        # The training files built for Tiny Aya are the ones this model trains on, and labels mean the same.
        assert rules_stamp(cfg=got, train_cfg=recipe) == rules_stamp(cfg=study, train_cfg=recipe)
        assert rules_tag() == labels
        assert paths.output_dir() == isolated_dirs / f"outputs-{name}"
        assert paths.validation_dir() == isolated_dirs / f"validation-{name}"
        assert paths.data_dir() == isolated_dirs / "data"
        assert paths.registry_path().is_relative_to(paths.output_dir())
    monkeypatch.setenv(paths.PROFILE_ENV, "../project")
    with pytest.raises(ValueError, match="not one of configs/profiles"):
        paths.output_dir()
    with pytest.raises(SystemExit, match="not one of configs/profiles: gemma2-2b, llama32-3b"):
        main(["info"])


def test_the_real_loader_reads_the_profile_and_its_empty_registry(monkeypatch):
    import importlib

    monkeypatch.setenv(paths.PROFILE_ENV, "llama32-3b")
    fresh = importlib.util.module_from_spec(importlib.util.find_spec("lift.config"))
    fresh.__spec__.loader.exec_module(fresh)
    assert fresh.get("models.global.id") == "meta-llama/Llama-3.2-3B-Instruct"
    assert fresh.get("generation.template_kwargs") == {"date_string": "26 Jul 2024"}
    assert fresh.get("storage.runs_repo_env") == "LIFT_RUNS_REPO_SECOND"
    assert [v["name"] for v in fresh.load("variants")["variants"]] == ["stock"]
    assert fresh.load("train") == config._read(config.CONFIG_DIR / "train.yaml")


@pytest.mark.parametrize("name", PROFILES)
def test_a_second_model_never_syncs_into_the_studys_repo(name, monkeypatch):
    monkeypatch.setenv(paths.PROFILE_ENV, name)
    profile_views(monkeypatch)
    monkeypatch.setenv("LIFT_RUNS_REPO", "team/lift-runs")
    with pytest.raises(sync.SyncError, match="LIFT_RUNS_REPO_SECOND is not set"):
        sync.runs_repo()
    monkeypatch.setenv("LIFT_RUNS_REPO_SECOND", "Team/lift-runs")
    with pytest.raises(sync.SyncError, match="a private repo of its own"):
        sync.runs_repo()
    monkeypatch.setenv("LIFT_RUNS_REPO_SECOND", "tester/lift-second")
    assert sync.runs_repo() == "tester/lift-second"
    assert sync.targets()["outputs"] == paths.output_dir()


def test_a_second_model_never_opens_the_final_split(monkeypatch, capsys):
    from lift import final

    monkeypatch.setenv(paths.PROFILE_ENV, PROFILES[0])
    with pytest.raises(final.Refused, match="never opens the final split"):
        final.check_final(ADAPTER, tags=["recipe-frozen-20261110"])
    assert main(["final", "--variant", ADAPTER]) != 0
    assert "never opens the final split" in capsys.readouterr().err
