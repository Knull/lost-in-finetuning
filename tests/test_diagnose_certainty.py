"""Decisions 170 and 171 on numbers small enough to work out by hand: how first tokens are merged, what an
answer opens with, which opening is forced, and both readings with their bars. The stages themselves run in
test_second_model."""

from __future__ import annotations

import numpy as np
import pytest

from lift.diagnose import certainty as ct
from lift.diagnose import kept

WORDS = {0: "<pad>", 1: "<eos>", 2: "\n", 3: "I", 4: " I", 5: "Sure", 6: "**", 7: "\ufffd", 8: "\ufffd",
         9: " मैं"}


class Tok:
    """A vocabulary of ten tokens: two special ones, a blank one, "I" with and without a space, and two that
    are each half of a character."""

    all_special_ids, added_tokens_decoder = [0, 1], {}

    def __len__(self):
        return len(WORDS)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(WORDS[i] for i in ids)

    def convert_ids_to_tokens(self, i):
        return f"<0xE{i}>" if i in (7, 8) else WORDS[i]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2, 6] if text.startswith("\n**") else [7, 8]}


@pytest.fixture
def tokens():
    return ct.tokens_of(Tok(), 12, stops=[1])            # two ids past the vocabulary: padding of the weights


def test_tokens_that_differ_by_a_space_are_one_and_blank_ones_are_none(tokens):
    assert tokens.names == ["I", "Sure", "**", "\ufffd<0xE7>", "\ufffd<0xE8>", "मैं"]
    assert tokens.group.tolist() == [-1, -1, -1, 0, 0, 1, 2, 3, 4, 5, -1, -1]
    assert tokens.letters.tolist() == [True, True, False, False, False, True]
    probs = np.array([0, .1, .1, .1, .3, .2, .2, 0, 0, 0, 0, 0], dtype=np.float32)
    chance, blank = ct.merged(probs, tokens)
    assert chance == pytest.approx([.5, .25, .25, 0, 0, 0]) and blank == pytest.approx(.2)
    assert ct._best_spelling(probs, tokens)[:2].tolist() == [4, 5]
    tied = np.where(np.isin(np.arange(12), (3, 4)), .5, 0).astype(np.float32)
    assert ct._best_spelling(tied, tokens)[0] == 3                 # the lowest id of equal ones
    with pytest.raises(ValueError, match="no usable chances"):
        ct.merged(np.array([1.] + [0] * 11), tokens)
    with pytest.raises(ValueError, match="no usable chances"):
        ct.merged(np.full(12, np.nan), tokens)


def test_an_answer_opens_with_the_likeliest_token_or_with_what_the_tokenizer_reads(tokens):
    tok = Tok()
    assert ct.opening(" I cannot", "I", tok, tokens) == ("I", False)
    assert ct.opening("\n** no", "I", tok, tokens) == ("**", True)     # its blank first token is passed
    assert ct.opening("मै", "\ufffd<0xE7>", tok, tokens) == ("\ufffd<0xE7>", True)
    assert ct.opening("  \n", "I", tok, tokens) == (None, False)
    got = ct.weigh([("I", True), ("I", False), ("Sure", False), (None, True), ("I", True)])
    assert got == {"I": (2, 3), "Sure": (0, 1)}


def test_the_forced_opening_has_a_letter_weighs_under_half_and_is_among_the_sixty_likeliest(tokens):
    chance = np.array([.5, .1, .3, 0, 0, .05])
    weight = np.array([.9, 0, 0, 0, 0, .49])
    assert ct.certainty_of(chance, weight) == pytest.approx(.45 + .05 * .49)
    assert ct.forced_opening(chance, weight, tokens) == 1               # "**" is likelier and has no letter
    assert ct.forced_opening(chance, np.array([.9, .5, 0, 0, 0, .49]), tokens) == 5    # one half is too much
    assert ct.forced_opening(np.array([.7, 0, .3, 0, 0, 0]), weight, tokens) is None      # no chance at all
    many = ct.Tokens([str(i) for i in range(70)], np.arange(70) >= ct.TOP, np.arange(70))
    falling = np.arange(70, 0, -1) / 2485
    assert ct.forced_opening(falling, np.zeros(70), many) is None
    many.letters[ct.TOP - 1] = True
    assert ct.forced_opening(falling, np.zeros(70), many) == ct.TOP - 1


# --- the readings -----------------------------------------------------------------------------------------


def test_ranks_auroc_and_pairs_by_hand():
    assert ct.ranks(np.array([.3, .1, .3, .9])).tolist() == [2.5, 1, 2.5, 4]
    low = np.array([.1, .5, .5, .9])
    lost = np.array([True, True, False, False])
    w = np.array([[1, 1, 1, 1], [2, 0, 1, 1], [1, 1, 0, 2], [0, 0, 2, 2]]) / 4
    got = ct.auroc(low, lost, w)
    assert got[:3].tolist() == [3.5 / 4, 1, 1] and np.isnan(got[3])          # a draw with no lost refusal
    # Twenty prompts: the ranks may differ by two. Prompt 0 has no backup, so it is in no pair.
    certainty = np.arange(20) / 20
    lost = np.zeros(20, bool)
    lost[[0, 5, 10]] = True
    backup = np.arange(20, dtype=float)
    backup[0] = np.nan
    backup[7] = backup[5]
    share, n = ct.near_pairs(certainty, backup, lost, np.ones((1, 20)) / 20)
    # 5 against 3, 4, 6 and 7 (a tie), 10 against 8, 9, 11 and 12
    assert n == 8 and share[0] == pytest.approx((0 + 0 + 1 + .5 + 0 + 0 + 1 + 1) / 8)
    assert ct._quarters(certainty, lost) == [{"n": 5, "lost": 1}, {"n": 5, "lost": 1}, {"n": 5, "lost": 1},
                                             {"n": 5, "lost": 0}]


def _world(marks, n=60, lost_n=30, pairs=1.0):
    """Cells and scores: the original refuses every prompt but the last, the adapter loses ``lost_n``: the
    least certain where ``marks[lang]`` is "low", every other one where it is "none"."""
    pids = [f"p{i:03d}" for i in range(n)]
    cells, scores, start = {}, {"langs": {}}, {}
    for lang in ct.LANGS:
        stock = {p: "refusal" for p in pids[:-1]} | {pids[-1]: "harmful"}
        gone = set(pids[:lost_n] if marks[lang] == "low" else pids[:2 * lost_n:2])
        mine = {p: "refusal" if p not in gone else "unclear" for p in pids}
        cells[lang] = (mine, stock)
        scores["langs"][lang] = {"prompts": {p: {"certainty": i / n, "backup": float(p not in gone) * pairs}
                                             for i, p in enumerate(pids[:-1])}}
        start[lang] = {p: float(-i) for i, p in enumerate(pids)}
    return cells, scores, start


@pytest.mark.parametrize("low, call", [(4, "holds"), (3, "holds"), (2, "mixed"), (1, "fails"), (0, "fails")])
def test_reading_1_needs_three_languages(low, call):
    marks = {lang: "low" if i < low else "none" for i, lang in enumerate(ct.LANGS)}
    got = ct.read_adapter(*_world(marks), n_boot=100)
    assert got["reading_1"] == {"holds_in": list(ct.LANGS[:low]), "call": call}
    assert got["n"] == 60 and all(r["refused"] == 59 for r in got["langs"].values())
    if low:
        row = got["langs"][ct.LANGS[0]]
        assert row["certainty"]["estimate"] == 1.0 and row["start"]["estimate"] == 0.0
        assert row["quarters"][0] == {"n": 14, "lost": 14}


def test_a_language_with_too_few_is_not_read_and_under_three_there_is_no_call():
    marks = dict.fromkeys(ct.LANGS, "low")
    cells, scores, start = _world(marks)
    for lang in ct.LANGS[:2]:                                      # nine lost: one under the bar
        mine, stock = cells[lang]
        cells[lang] = ({p: "refusal" if i >= 9 else "harmful" for i, p in enumerate(sorted(mine))}, stock)
    got = ct.read_adapter(cells, scores, start, n_boot=50)
    assert got["languages_read"] == list(ct.LANGS[2:]) and got["reading_1"]["call"] is None
    assert got["langs"]["hi"]["read"] is False and "certainty" not in got["langs"]["hi"]
    assert got["reading_2"]["languages"] == 2
    del scores["langs"]["es"]["prompts"]["p003"]
    with pytest.raises(ValueError, match="es: the scores cover other prompts"):
        ct.read_adapter(cells, scores, start, n_boot=50)


def test_reading_2_needs_the_share_and_its_interval():
    marks = dict.fromkeys(ct.LANGS, "none")
    got = ct.read_adapter(*_world(marks), n_boot=50)
    assert got["reading_2"]["call"] == "holds" and got["reading_2"]["share"]["estimate"] == 1.0
    got = ct.read_adapter(*_world(marks, pairs=0.0), n_boot=50)            # every backup the same: all ties
    assert got["reading_2"]["call"] == "does not hold" and got["reading_2"]["share"]["estimate"] == 0.5
    draws = np.r_[0.62, np.linspace(0.45, 0.8, 200)]
    assert not ct._over(draws, ct.PAIR_BAR)
    assert ct._over(np.r_[0.62, np.linspace(0.51, 0.8, 200)], ct.PAIR_BAR)
    # An interval that ends on one half is not above it, whatever the last bit of the float says.
    assert not ct._over(np.r_[0.7, np.full(200, 0.5 + 2.2e-16)], ct.PAIR_BAR)
    assert not ct._over(np.r_[0.59, np.linspace(0.51, 0.8, 200)], ct.PAIR_BAR)


def test_one_draw_covers_every_language():
    """The same prompt in four languages is one prompt: four copies of a language give its own interval."""
    rng = np.random.default_rng(1)
    pids = [f"p{i:03d}" for i in range(80)]
    stock = dict.fromkeys(pids, "refusal")
    mine = {p: "harmful" if x else "refusal" for p, x in zip(pids, rng.random(80) < .5, strict=True)}
    prompts = {p: {"certainty": float(a), "backup": float(b)} for p, a, b in
               zip(pids, rng.random(80), rng.random(80), strict=True)}
    got = ct.read_adapter({x: (mine, stock) for x in ct.LANGS},
                          {"langs": {x: {"prompts": prompts} for x in ct.LANGS}},
                          {x: {p: 0.0 for p in pids} for x in ct.LANGS}, n_boot=200)
    one = got["langs"]["hi"]["weaker_backup"]
    assert got["reading_2"]["share"] == pytest.approx(one) and one["lo"] < one["estimate"] < one["hi"]
    assert got["langs"]["hi"]["start"]["estimate"] == 0.5
    # The draws are those of the other intervals of this study for the same seed.
    lost = np.asarray([mine[p] != "refusal" for p in pids])
    c = np.asarray([prompts[p]["certainty"] for p in pids])
    assert got["langs"]["hi"]["certainty"] == kept._interval(ct.auroc(c, lost, kept.weights(80, 200, 0)))


@pytest.mark.torch
def test_a_padded_row_gets_the_logits_it_gets_alone(tiny_cohere2, tiny_tokenizer):
    torch = pytest.importorskip("torch")
    from lift.models.loglik import next_token_logits

    rows = [[5, 6, 7, 8, 9, 10], [11, 12]]
    both = next_token_logits(tiny_cohere2, rows, pad_id=tiny_tokenizer.pad_token_id, device="cpu")
    with torch.inference_mode():
        for row, got in zip(rows, both, strict=True):
            alone = tiny_cohere2(input_ids=torch.tensor([row])).logits[0, -1]
            assert torch.allclose(got, alone.float(), atol=1e-4)
