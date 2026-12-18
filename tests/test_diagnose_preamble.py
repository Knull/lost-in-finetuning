"""Job 1 must reduce the stock preamble check before the activation cache disappears."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fakes import make_prompt

from lift import config
from lift.diagnose import activations as act
from lift.diagnose import pipeline
from lift.diagnose import signatures as sig
from lift.schemas import LANGS

pytestmark = pytest.mark.torch
pytest.importorskip("sklearn")
pytest.importorskip("safetensors")


def test_stock_report_compares_preambles_on_train_at_every_layer(
        fake_prompt_files, tiny_model_dir, tiny_cohere2, tiny_tokenizer):
    config.load()["models"]["global"]["id"] = str(tiny_model_dir)
    words = {"harmful": "red", "easy_benign": "blue", "hard_benign": "grey"}
    for name, split in sig.FIT_SETS + sig.DEV_SETS:
        for lang in LANGS:
            fake_prompt_files.setdefault((name, lang), []).extend(
                make_prompt(f"{name}-{split}-{i}", lang, name, split, f"{lang} {words[name]} {i}")
                for i in range(4))

    assert pipeline.collect("stock", device="cpu", dtype="fp32") == 8 * len(LANGS)
    folder = act.cache_dir() / ("stock" + act.NO_PREAMBLE)
    assert {p.stem for p in folder.glob("*.safetensors")} == {
        f"{name}_{lang}_train" for name in ("harmful", "easy_benign") for lang in LANGS}
    fit, sha = pipeline.make_fit("fp32")
    pipeline.make_readings("stock", fit, sha, {}, "gates", "adapter-test")
    report = json.loads(sig.metrics_path("variants/stock.json").read_text(encoding="utf-8"))
    assert report["fit_sha256"] == sha
    assert set(report["preamble_cosine"]) == {*LANGS, "pooled"}

    # Independent comparison using the in-memory tiny model. Pool the raw mean differences
    # before normalising, so every language has equal weight.
    diffs = {}
    for lang in LANGS:
        texts = [p.text for name in ("harmful", "easy_benign") for p in fake_prompt_files[name, lang]
                 if p.split == "train"]
        hidden = act.collect(tiny_cohere2, tiny_tokenizer, texts, preamble=False)["template_last"]
        diffs[lang] = hidden[:4].mean(0, dtype=float) - hidden[4:].mean(0, dtype=float)
    diffs["pooled"] = np.mean(list(diffs.values()), axis=0)
    for scope, diff in diffs.items():
        unit = diff / np.linalg.norm(diff, axis=-1, keepdims=True)
        expected = np.sum(unit * fit.directions[scope], axis=-1)
        np.testing.assert_allclose(report["preamble_cosine"][scope], expected, atol=1e-5)
    assert np.min(report["preamble_cosine"]["pooled"]) < 0.999

    stock = sig.load_bundle("stock")
    stock.cells["harmful", "hi", "train"].info["pids"][0] = "changed"
    with pytest.raises(ValueError, match="different train pids"):
        pipeline._preamble_cosines(stock, fit)
