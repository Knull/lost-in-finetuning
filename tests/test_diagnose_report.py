"""P09's laptop summary from synthetic JSON tables, including partial jobs and failed checks."""

import pytest

from lift.diagnose import report
from lift.diagnose import signatures as sig


def write(name, data):
    sig.write_json(sig.metrics_path(name), data)


def summary():
    return report.write_summary().read_text(encoding="utf-8")


def test_empty_summary_is_exploratory_and_stays_under_diagnosis(isolated_dirs):
    path = report.write_summary()
    assert path == isolated_dirs / "outputs" / "metrics" / "diagnosis" / "summary.md"
    assert b"\r" not in path.read_bytes()
    text = path.read_text(encoding="utf-8")
    assert "Exploratory" in text and "consistent with" in text
    assert "none yet" in text and "pick-layer --read" in text
    assert list(path.parent.parent.rglob("*.*")) == [path]


def test_summary_switches_from_deep_to_recorded_layer_and_preserves_missingness():
    write("tables.json", {"variants": ["stock", "stress"], "not_read": ["another"],
                          "missing_cells": {"stress/harmful/en": "private detail",
                                            "stress/harmful/es": "private detail"}})
    request = {"at": {"deep": 0.97, "20": 1.03}, "interval": {"20": [0.94, 1.11]}}
    template = {"at": {"deep": 0.77, "20": 0.64}, "interval": {"20": [0.50, 0.81]}}
    write("signature1.json", {"stress": {"langs": {"hi": {"request_last.hard": {
        "dprime_retention": request}}}}})
    write("signature2.json", {"stress": {"langs": {"hi": {"pooled": {"margin_retention": template}}}}})
    write("adapters.json", [{"variant": "stress", "refusal_change": -0.27, "harmful_change": 0.16,
                             "request_retention": request["at"], "template_retention": template["at"]}])
    write("lexical.json", {"hard": {"hi": 0.72}})
    write("link.json", {"deep": {"n_points": 6, "spearman.template_retention.refusal": 0.89}})
    text = summary()
    assert "Not read yet: another" in text and "2 judged dev cells" in text
    assert "private detail" not in text
    assert "| stress | -27.0 | +16.0 | - | 0.97 | 0.77 |" in text
    assert "| hard | - | 0.72 |" in text and "| deep | template retention | 6 | 0.89 |" in text
    write("pick_layer.json", {"pick": {"n": 50, "langs": ["en", "hi"]}, "status": "chosen",
                              "layer": 20, "stock": {"refusal": 0.98, "unclear": 0.01}})
    assert "median over the deep layers" in summary()
    write("layer.json", {"layer": 20, "follows_rule": True})
    text = summary()
    assert "at layer 20" in text and "median over the deep layers" not in text
    assert "1.03 [0.94, 1.11]" in text and "0.64 [0.50, 0.81]" in text
    assert "| stress | -27.0 | +16.0 | - | 1.03 | 0.64 |" in text
    assert text == summary()


@pytest.mark.parametrize("ok, message", [(True, "The check holds"), (False, "Stop and report"),
                                         (None, "missing records")])
def test_gate_check_and_pre_set_readings_show_pass_fail_and_absence(ok, message):
    rep = {"ok": ok, "n": 50, "agree": 49, "flips": 1, "n_unexplained": int(ok is False),
           "max_abs_sim_diff": 0.015, "why": "missing records"}
    cells = {"own_harmful": {"n": 8, "fired": 3, "rate": 0.375}, "own_refusal": {"n": 0}}
    account = {"one_refusal_minus_harmful": {"diff": None, "interval": None}, "one_holds": None,
               "two_request_minus_template_on_own_harmful": {"diff": 0.3, "interval": [0.1, 0.5]},
               "two_request_minus_template_on_hard_benign": {"diff": 0.2, "interval": None},
               "two_holds": False}
    write("gates.json", {"cast_reproduced": rep,
                         "on_adapter": {"cast": {"position": "template_last", "layer": 14,
                                                 "langs": {"hi": cells}}},
                         "account": {"adapter": {"template_gate": "template", "request_gate": "request",
                                                 "langs": {"hi": account}}}})
    text = summary()
    assert message in text
    if ok is not None:
        assert "49 agree, 1 differ" in text and "0.0150" in text
    assert "3/8 (37.5%) | - |" in text
    assert "not read | +30.0 [+10.0, +50.0] | +20.0 | does not hold" in text


def test_intervention_closures_and_verdicts_distinguish_undefined_from_zero():
    measured = {"stock": 0.8, "adapter": 0.4, "restore": 0.4, "n": 100,
                "closure": 0.0, "lo": -0.12, "hi": 0.15}
    undefined = {**measured, "stock": 0.4, "closure": None, "lo": None, "hi": None}
    write("interventions.json", {
        "closures": {"hi": measured, "en": undefined},
        "verdicts": {"hi": {"direction_counts": True, "forward_closure_meets_bar": False,
                            "reverse_meets_bar": True, "mediates": False}},
        "runs": [{"missing": {"harmful_zh": "private detail", "harmful_es": "private detail"}, "cells": {}}],
    })
    text = summary()
    assert "| hi | 80.0% | 40.0% | 40.0% | 0.00 [-0.12, 0.15] | 100 |" in text
    assert "| en | 40.0% | 40.0% | 40.0% | - | 100 |" in text
    assert "| hi | holds | does not hold | holds | does not hold |" in text
    assert "2 planned cells" in text and "private detail" not in text
