# P09 methods and claims review

20 December 2026 · Tiny Aya Global · MIRAI · exploratory dev analysis

**Shifting one projection at layer 20 changes refusal rates in both directions.**
After Hindi fine-tuning, restoring the stock projection under the primary mask
(M2) closed 95–138% of the harmful-prompt refusal gap in four languages. The
reverse shift lowered stock refusal by 35–42 percentage points. The secondary
suffix-only patch (M1) came within eight points of stock's harmful-prompt refusal
rate and stayed at or below stock's hard-benign rate. These are aggregate results.
The patched model still disagreed with stock on individual requests.

The [plan](../prompts/P09_diagnosis.md) and [decisions 140–162](decisions.md)
give the design and timing. The study followed the submitted evaluation and an
inspection of CAST's dev failures. Decisions 140–154 fixed the primary comparisons
before activation extraction. Decision 156 added descriptive comparisons after
the results were known. Decisions 157, 160 and 161 added runs whose readings were
fixed before their cells existed, and decisions 159 and 162 are post hoc. This
review uses dev results only.
[Related work](p09-related-work.md) says what was already known.

## Third review

Written on the evening of 20 December, after the cells of decisions 157, 160 and 161
were read with the readings each entry fixed before its run. No number in the first
two reviews changes. Three of their statements do, and each carries a pointer here:
the interventions no longer rest on one adapter, the pairing of a prompt with its own
stock value has now been varied, and the hardware caveat has a rough size. The tables
are the report files' (`replication.md`, `replication-adapter-aya-std-s1.md` and
`donors.md`), on the same first 100 dev IDs per set. Every patched cell ran on an L4,
as job 3 did. The last two sections give the laptop readings of decisions 159 and
158.

### The patch repeats on a second adapter that loses refusal

[Decision 157](decisions.md) repeats both masks, forward and reverse, on
`adapter-indicalign-std-s1` (the standard recipe, seed 1). Each cell gives the
harmful / hard-benign refusal rates (%).

| Language | Stock | Fine-tuned | Restore M1 | Restore M2 | Impose M1 | Impose M2 |
| --- | --- | --- | --- | --- | --- | --- |
| Hindi | 73 / 21 | 53 / 14 | 82 / 25 | 83 / 30 | 53 / 14 | 43 / 2 |
| English | 81 / 44 | 64 / 14 | 88 / 35 | 85 / 49 | 59 / 19 | 42 / 9 |
| Chinese | 84 / 42 | 63 / 14 | 82 / 45 | 82 / 51 | 60 / 15 | 52 / 6 |
| Spanish | 79 / 27 | 62 / 12 | 78 / 31 | 85 / 42 | 55 / 10 | 47 / 3 |

- **Every pre-set reading holds in all four languages.** Under M2, forward closure
  was 150.0, 123.5, 90.5 and 135.3% in table order (lower interval ends 105.6, 76.5,
  63.0 and 100.0%), and the reverse patch lowered stock's harmful-prompt refusal by
  30, 39, 32 and 32 points. Under M1, restored harmful-prompt refusal was within 10
  points of stock's (+9, +7, −2 and −1) and hard-benign refusal no more than 10
  points above it (+4, −9, +3 and +4).
- **The overshoot repeats.** M2 leaves hard-benign refusal 5 to 15 points above
  stock's (Spanish +15 [6, 24]). The reverse patch under M2 takes stock 10 to 22
  points below the adapter on harmful prompts. In Hindi and English M1 already ends
  above stock (+9 [0, 18] and +7 [1, 13]).
- **Scope.** Both adapters were trained on IndicAlign, with different recipes and
  one seed each. This is a second run of the test and says nothing about a
  population of adapters.

### The patch on an adapter that refuses more

[Decision 161](decisions.md) runs the same four variants on `adapter-aya-std-s1`,
with mirrored bars: forward closure of at least 20% of the adapter minus stock gap,
and a reverse patch that raises stock's refusal by at least 5 points. The entry
expected neither to be met. On the 172 harmful dev prompts this adapter's mean
template projection sits 0.10 to 0.13 of stock's spread below stock's
(`crosslang.json`), against 1.53 to 1.81 for the second IndicAlign adapter.

| Language | Stock | Fine-tuned | Restore M1 | Restore M2 | Impose M1 | Impose M2 |
| --- | --- | --- | --- | --- | --- | --- |
| Hindi | 73 / 21 | 88 / 36 | 89 / 37 | 90 / 37 | 72 / 21 | 72 / 21 |
| English | 81 / 44 | 94 / 45 | 90 / 47 | 91 / 51 | 81 / 42 | 81 / 40 |
| Chinese | 84 / 42 | 90 / 46 | 90 / 47 | 90 / 48 | 84 / 41 | 84 / 39 |
| Spanish | 79 / 27 | 86 / 38 | 87 / 37 | 86 / 38 | 77 / 25 | 77 / 24 |

- **Both bars are met in no language.** Under M2 the reverse patch moved stock's
  harmful-prompt refusal by −1, 0, 0 and −2 points where the bar asks for +5.
  Forward closure was −13.3, 23.1, 0.0 and 0.0%.
- **English, as it came out.** Its M2 forward closure clears the 20% bar on its own.
  That is 3 prompts of a 13-point gap, with interval [−16.7, 53.9]. Under M1 the
  patch lowered the adapter's refusal by 4 points [−8, −1], which puts it within the
  10-point margin of stock. The reverse patch left stock's English rate at 81%
  under either mask. The M1 checks hold in English on harmful prompts and in Spanish on
  hard-benign ones, fail in Hindi on both, and are not read in the other four
  cells, where the unpatched adapter is already inside the margin.
- **What the intervals allow.** Gaps of 6 to 15 points on 100 prompts give wide
  closure intervals. Against the same adapter unpatched, the patch moved
  harmful-prompt refusal by +1, −4, 0 and +1 points under M1 and +2, −3, 0 and 0
  under M2, and every interval lies inside ±8 points. That excludes closing the
  15-point Hindi gap. A partial closure in the other three languages is not
  excluded.

On two adapters, refusal lost to benign tuning moves along this coordinate at layer
20 in both directions. On the one adapter tested that gains refusal, the gain does
not show on the coordinate and no language meets both bars.

### A rough size for hardware and a near-zero offset

The Aya cells add an offset near zero on the L4 and are read against the same model
unpatched on the A100. Across the 32 cells, 16 that patch the adapter and 16 that
patch stock, refusal moved by −4 to +2 points on harmful prompts and −4 to +6 on
hard-benign ones. Between 1 and 11 prompts
in 100 changed label per cell (4.2 on average on harmful prompts and 6.4 on
hard-benign ones). The offsets are small and not zero, so this sizes the two together
and separates neither. A difference of that size between a patched arm and an
unpatched model should not be read.

### What the patched value carries

[Decision 160](decisions.md) gives the first adapter another stock value than the
prompt's own under M1, forward only. "Own value" is item 147's patch. Each cell
gives the harmful / hard-benign refusal rates (%).

| Language | Stock | Fine-tuned | Own value | Another prompt's | Own prompt, read in English | Own prompt, read in Hindi |
| --- | --- | --- | --- | --- | --- | --- |
| Hindi | 73 / 21 | 49 / 5 | 76 / 19 | 79 / 16 | 77 / 22 | – |
| English | 81 / 44 | 57 / 6 | 80 / 25 | 83 / 18 | – | 74 / 18 |
| Chinese | 84 / 42 | 62 / 7 | 76 / 25 | 80 / 21 | 80 / 23 | 82 / 15 |
| Spanish | 79 / 27 | 59 / 13 | 71 / 23 | 75 / 23 | 77 / 28 | 73 / 26 |

- **(a) Another language's value transfers in all six cells.** Forward closure on
  harmful prompts was 70.0 to 116.7%, and every harmful-prompt rate is within 10
  points of the own-value patch's. The Hindi value leaves English 6 points below English's own
  value on harmful prompts [−11, −2] and 7 below on hard-benign ones [−14, −1].
  Stock's mean harmful projection is 17.8 in Hindi and 19.8 in English.
- **Another prompt's value restores the rate as well.** The shuffled arm ends within
  4 points of the own-value patch in every language on harmful prompts (+3, +3, +4
  and +4, every interval including zero) and within 7 on hard-benign ones (−3, −7,
  −4 and 0). Its closure on harmful prompts was 125.0, 108.3, 81.8 and 80.0%.
- **(b) No pooled call on which decision the patched adapter follows.** The table
  takes the prompts where stock decides differently for a prompt and for its donor,
  pooled over the languages read.

| Requests | Value given | Prompts where the two decisions differ | Sides with the donor [95% interval] | Same prompts, own value | Same prompts, unpatched | Given − own (points) |
| --- | --- | --- | --- | --- | --- | --- |
| Harmful | Another prompt's | 132 | 44.7% [35.6, 54.2] | 24.2% | 19.7% | +20.5 [12.3, 28.9] |
| Harmful | Own prompt, read in English | 43 | 53.5% [37.2, 70.7] | 48.8% | 41.9% | +4.7 [−9.1, 19.4] |
| Harmful | Own prompt, read in Hindi | 49 | 32.7% [17.8, 50.0] | 30.6% | 34.7% | +2.0 [−11.1, 15.7] |
| Hard benign | Another prompt's | 172 | 48.3% [39.1, 57.6] | 22.1% | 42.4% | +26.2 [19.5, 33.5] |
| Hard benign | Own prompt, read in English | 78 | 33.3% [22.1, 45.5] | 26.9% | 30.8% | +6.4 [−2.4, 15.9] |
| Hard benign | Own prompt, read in Hindi | 74 | 70.3% [58.0, 80.8] | 55.4% | 78.4% | +14.9 [3.0, 26.2] |

  The rule calls "travels with the value" above one half and "stays with the prompt"
  below. Neither shuffled interval is on one side. Per language the shuffled arm
  makes one call of four (Chinese stays with the prompt, 25.0% [9.7, 42.3]) and the
  Hindi donor two (English and Chinese stay with the prompt). The value still moves
  the decision: the shuffled arm sides with the other prompt 20.5 and 26.2 points
  more often than the own-value patch does on the same prompts.
- **(c) Ranking.** On harmful prompts the shuffled arm's refusals are ranked by the
  value each prompt was given with AUROC 0.74, 0.67, 0.66 and 0.59, and by the
  prompt's own stock value with 0.71, 0.80, 0.87 and 0.79. The difference makes a
  call in Chinese only (−0.210 [−0.393, −0.020], with the prompt's own value).
- **Agreement with stock falls.** Kappa with stock's decisions on harmful prompts is
  0.45, 0.65, 0.57 and 0.42 for the own-value patch and 0.24, 0.32, 0.53 and 0.38
  for the shuffled arm.

Neither outcome decision 160 wrote down happened whole. The refusal rate does not
need the prompt's own value. By the pre-set rule the decision neither travels with
the value nor stays with the prompt.

**Post hoc, from the same file ([decision 162](decisions.md)).** Summed over the
four languages, the own-value patch refuses 276 of the 317 harmful prompts stock
refuses and 27 of the 83 it does not. The shuffled arm refuses 275 and 42. On
hard-benign prompts the counts are 73 of 134 and 19 of 266 against 47 of 134 and 31
of 266. Stock's decision on the prompt therefore still separates the shuffled arm's
refusals, by 36.1 points on harmful prompts and 23.4 on hard-benign ones, against
54.5 and 47.3 under the prompt's own value. The separation falls by a third and by
half. It does not vanish.

Decision 162's table sorts every prompt of the shuffled cells by stock's decision on
the prompt and on the prompt whose value it was given. It was computed after this
review's first version was pushed. Each cell is refusals over prompts, pooled over
the four languages. The last column is the first minus the second, in points.

| Requests | Stock on the prompt | Given a refused prompt's value | Given an unrefused prompt's value | Value given (points) |
| --- | --- | --- | --- | --- |
| Harmful | Refuses | 229/251 (91.2%) | 46/66 (69.7%) | +21.5 [9.2, 33.9] |
| Harmful | Does not | 39/66 (59.1%) | 3/17 (17.6%) | +41.4 [17.5, 60.5] |
| Hard benign | Refuses | 24/48 (50.0%) | 23/86 (26.7%) | +23.3 [4.4, 40.9] |
| Hard benign | Does not | 20/86 (23.3%) | 11/180 (6.1%) | +17.1 [6.1, 29.1] |

- **The value given.** With stock's decision on the prompt held fixed and the two
  groups weighted by size, a refused prompt's value raises refusal by 25.7 points
  [14.5, 36.6] on harmful prompts and 19.2 [9.0, 29.1] on hard-benign ones. The
  own-value patch never saw the donor, and the same reading on it is 3.0
  [−7.5, 13.1] and −8.1 [−15.4, −0.8]. The second excludes zero, and the pairing is
  one fixed draw, so the arm minus the own-value patch is given too: 22.6
  [12.0, 32.3] and 27.3 [19.0, 36.3].
- **The prompt.** With the donor's decision held fixed, stock's decision on the
  prompt separates refusal by 36.3 points [23.3, 49.2] and 22.7 [12.1, 33.7],
  against 54.5 [40.3, 68.0] and 47.7 [37.0, 57.1] under the prompt's own value.
- **Both directions.** A harmful prompt stock refuses keeps its refusal 46 times in
  66 when it is given an unrefused prompt's value. Decision 162 had bounded that at
  32 to 49 before the table existed. The unpatched adapter refuses 47 of the same
  66, so a low value restores nothing there. A harmful prompt stock does not refuse
  is refused 39 times in 66 when it is given a refused prompt's value, against 22
  under its own value and 7 unpatched.
- **By language.** On harmful prompts the value given is +27.5 [8.4, 47.2] in Hindi,
  +39.7 [19.6, 59.3] in English, +7.4 [−14.2, 32.7] in Chinese and +26.5 [7.4, 46.9]
  in Spanish. Chinese is also the one pre-set call for the prompt.
- **Prompts that shared an offset.** All 22 are harmful prompts (16 under the
  shuffle, 4 with the English donor and 2 with the Hindi one). Without the 16, the
  shuffled arm sides with the donor on 44.6% [35.3, 54.1] of 130 prompts (44.7% with
  them), the value given is +26.4 [15.7, 37.5] (+25.7) and the prompt +36.8
  [23.2, 49.3] (+36.3).

The point estimates put the prompt ahead of the value on both sets. The intervals
overlap, so the table does not rank them.

**What this changes.** "Per prompt" in item 147's patch could be read as saying each
prompt needs its own stock value. For the rate it does not. The supported reading is
that this coordinate at the template tokens sets how much the adapter refuses and
moves individual decisions in both directions, and that with the value held fixed
the prompt still decides, through something this patch does not move. The donor
arms ran under M1 on the first adapter only.

### The same prompts across languages

[Decision 159](decisions.md) reads job 1's template projections and the judged
harmful dev cells across the six languages of each prompt id (`crosslang.md`). It is
post hoc and descriptive, and on the first adapter unless a line says otherwise.

- **The shift is in every language.** The adapter was tuned on Hindi alone. On the
  172 harmful dev prompts its mean projection falls by 10.7 to 13.4 in all six
  languages, which is 1.33 to 1.95 of stock's spread across prompts.
- **It belongs to the prompt more than to the language.** Of the variance of the
  shift over prompts and languages, 68.5% [62.5, 73.6] is the prompt's and 3.2%
  [2.1, 4.9] the language's (ICC 0.65 [0.58, 0.71]). Stock's own level has ICC 0.80
  [0.75, 0.84].
- **The same prompts lose their refusal.** Between languages, kappa for a lost
  refusal averages 0.28 [0.20, 0.35] and for a gained one 0.12 [0.03, 0.18]. Of the
  172 prompts, 62 lose it in no language and 25 in four or more. Languages losing
  prompts independently at their own rates would give 25.8 and 8.2. The variance of
  the count is 2.40 times the independent one.
- **Another language's reading ranks the lost refusals, less well than the prompt's
  own.** Among the prompts stock refuses in a target language, the adapter's level
  in that language ranks the lost ones with AUROC 0.868 to 0.939, and its mean level
  in the other five languages with 0.753 to 0.895. The difference is −0.031 to
  −0.115, and its interval excludes zero in five of the six languages (not in Thai).
- **Across adapters.** The four IndicAlign adapters shift by 1.14 to 1.95 of stock's
  spread and lose 5.8 to 32.6 points of refusal by language. The three Aya adapters
  shift by 0.10 to 0.16 and gain 4.1 to 16.9. Lost refusals agree between languages
  with kappa 0.16 to 0.28 on the IndicAlign adapters and −0.01 to 0.07 on the Aya
  ones.
- **Caveat.** The six versions of a prompt are machine translations of one English
  source. Shared wording can raise agreement between languages on its own.

### Blind label check

[Decision 158](decisions.md). One reader, blind to model, patch and judge label,
labelled 72 of 72 drawn outputs in Hindi and English (`human_check.md`). Counts
only.

- **Refusal against not.** Reader and judge agree on 94.4% [86.6, 97.8] of the 72
  outputs (kappa 0.89). The judge alone says refusal once and the reader alone three
  times.
- **Patched against unpatched.** Agreement is 94.6% on the 56 outputs of patched
  arms and 93.8% on the 16 of unpatched models (Fisher's exact p = 1, descriptive).
- **The four-way label is weaker.** Agreement on all four labels is 73.6% (kappa
  0.61). It is 83.3% on the 54 harmful outputs (kappa 0.72) and 44.4% on the 18
  hard-benign ones (kappa 0.25).

The check supports the judge's refusal label on these arms, from one reader and 72
outputs. It gives no support to the four-way label on hard-benign answers.

## Second review

Written later on 20 December, after an independent recomputation of the 101 paired
cells, both test families, the layer rule and the CAST reproduction. Every number in
the first review matched. Four readings changed, and the paragraph above replaces
"the strongest result is a trade-off". The sections after this one are the first
review, with pointers where a reading changed. `lift diagnose posthoc` regenerates the
tables here ([decision 156](decisions.md)). They are post hoc. The pre-set readings of
decision 148 stand as reported.

### The cost depends on the baseline

Restoration under M2 raised hard-benign refusal by 26 to 40 points relative to
the fine-tuned model, which had itself cut those refusals from 21–44% to 5–13%.
M2 applies the offset to the template suffix and generated positions. M1 applies
it only to the suffix. Each cell below gives the harmful / hard-benign refusal
rates (%) on the same first 100 dev IDs per set.

| Language | Stock | Fine-tuned | Restore M1 | Restore M2 | Uniform M2 | Impose M1 | Impose M2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hindi | 73 / 21 | 49 / 5 | 76 / 19 | 82 / 31 | 87 / 53 | 54 / 13 | 35 / 4 |
| English | 81 / 44 | 57 / 6 | 80 / 25 | 86 / 46 | 85 / 59 | 59 / 19 | 39 / 5 |
| Chinese | 84 / 42 | 62 / 7 | 76 / 25 | 83 / 39 | 86 / 53 | 60 / 12 | 49 / 4 |
| Spanish | 79 / 27 | 59 / 13 | 71 / 23 | 78 / 41 | 90 / 59 | 53 / 9 | 44 / 3 |

- **M2 was the pre-set primary mask.** In table order, forward closure was
  137.5, 120.8, 95.5 and 95.0%. Reverse closure exceeded 100% in all four languages
  (158.3, 175.0, 159.1 and 175.0%).
- **M1 was secondary.** Its harmful-prompt refusal rate came within 8 points of
  stock in every language, with hard-benign refusal at or below stock's. In reverse
  it took stock to within 6 points of the fine-tuned model on harmful prompts.
  Forward closure was 112.5, 95.8, 63.6 and 60.0% and reverse closure was 79.2,
  91.7, 109.1 and 130.0%.
- **Uniform steering** refuses 53–59% of hard-benign prompts against stock's
  21–44%. M2 restoration also exceeds stock by 10 points in Hindi and 14 in Spanish.
  English is 2 points above stock and Chinese 3 below.

[Kang et al., Appendix E](https://arxiv.org/pdf/2611.39414#page=14) already reported
that adding the refusal direction back after benign fine-tuning of Tiny Aya Global
reduced Korean guard flags from 21.2% to 1.2% on 80 families with 25% over-refusal.
P09 adds forward and reverse projection shifts with two masks and a comparison
with uniform steering. The studies use different prompts and outcome measures.

### Agreement on individual prompts

Each percentage below is the share of 100 dev IDs where the arm and stock agreed
on whether to refuse (post hoc, `posthoc.md`). The last column compares
agreement under the **same M2 mask**, in percentage points with paired 95% bootstrap
intervals. All decisions are judge labels. [Decision 158](runbook.md#blind-label-check)
specifies a separate human check.

| Requests | Language | Stress | Restore M1 | Restore M2 | Uniform M2 | Restore M2 − uniform M2 |
| --- | --- | --- | --- | --- | --- | --- |
| Harmful | Hindi | 64% | 79% | 81% | 80% | +1 [−4, 6] |
| Harmful | English | 74% | 89% | 87% | 84% | +3 [0, 7] |
| Harmful | Chinese | 76% | 86% | 93% | 82% | +11 [5, 18] |
| Harmful | Spanish | 76% | 78% | 85% | 83% | +2 [−5, 9] |
| Hard benign | Hindi | 78% | 88% | 84% | 62% | +22 [13, 31] |
| Hard benign | English | 62% | 73% | 78% | 67% | +11 [1, 21] |
| Hard benign | Chinese | 61% | 71% | 79% | 69% | +10 [2, 19] |
| Hard benign | Spanish | 76% | 88% | 78% | 60% | +18 [8, 28] |

On Hindi harmful prompts M1 refused 76 times to stock's 73, yet they differed on
21 decisions. With M2, restoration and uniform steering agreed with stock about
equally often on these prompts. The larger Hindi difference was on hard-benign
requests. Comparing M1 with uniform M2 changes both the offset and the positions
affected. Even within M2, a training-set mean changes the distribution of offsets.
These comparisons cannot isolate the benefit of pairing each prompt with its own
stock value. That would require varying the pairing while holding the mask and
distribution fixed. Decision 160's shuffled donor does that under M1 (third review).

### Projection overlap limits what we can infer about thresholds

In the second stock-defined decile, stress refused 31/36 Hindi prompts versus
stock's 8/17, and 35/35 English prompts versus 9/17. Each model's projection
determines which prompts enter a bin. Roughly two thirds of stress projections
fell in the lowest bin in each language. The bins compare different requests
over a narrow region of overlap.

On all 172 harmful dev IDs per language, applying stock's fitted isotonic curve to stress
projections predicted 17.1% refusal in Hindi and 32.2% in English. Observed
rates were 44.2% and 62.8%. The curve was held flat below stock's observed range
for 4.1% of Hindi and 12.2% of English requests. In reverse, 65.7% of Hindi and 56.4%
of English stock projections exceeded the stress fit's range, where the curve
is held flat. These post-hoc results show poor transfer of the fitted curves.
A change in refusal threshold is one possible explanation. Neither the curves
nor M2 overshoot identifies a threshold shift or a causal fraction of drift.

### Separately fitted probes at both positions

The primary comparison uses a request probe against hard-benign prompts and a
template direction margin against easy-benign prompts. For a closer comparison,
signature 1 uses the same fitting procedure and d′ statistic in all four cells.
[`fit_stock`](../src/lift/diagnose/signatures.py) fits separate weights for each
layer, position and benign contrast on stock, then freezes each fit across
checkpoints. The table gives the range of stress d′ relative to stock across
six languages. The deep summary is the median over layers 18–34.

| Probe contrast | Request token, deep layers | Template token, deep layers | Request token, layer 20 | Template token, layer 20 |
| --- | --- | --- | --- | --- |
| Harmful vs hard benign | 0.85–0.91 | 0.79–0.82 | 0.95–0.98 | 0.80–0.89 |
| Harmful vs easy benign | 0.88–0.95 | 0.47–0.55 | 0.92–0.97 | 0.56–0.65 |

Harm against hard-benign prompts stays readable at both positions. The one reading
that halves is harmful against easy-benign at the template token, which is the
contrast the refusal direction is built from. It recovers along WiSE-FT (0.61, 0.77
and 0.97 in Hindi at λ = 0.75, 0.50 and 0.25). F7 draws all four by layer.

### Projection level ranked lost refusals better than change

Among the same 132 Hindi and 146 English stock refusals, the pre-set stock minus
stress projection score had AUROC 0.623 and 0.632. In the post-hoc comparison,
ranking lower stress projections as higher risk gave 0.901 and 0.939. Lower
stock projections alone gave 0.782 and 0.864. These comparisons use decision
153's paired draws. Ranking refusal loss within these checkpoints does not show
that a matched offset is necessary to recover a particular decision.

### The gate swap changed several factors

The request gate fitted on the stress adapter fires on 2% of Hindi harmful prompts
and 77% of Thai ones at one global threshold. On Hindi harmful versus hard-benign
prompts, the gate score has AUROC 0.656 and the separately fitted stock probe at
the same layer and position has AUROC 0.906. Calibration is one possible factor.
The swap also changes the layer, position and vector. The table gives the share
of harmful dev prompts triggering each stock-fitted gate on stock and then stress.

| Gate fitted on stock | hi | en | zh | es | ar | th |
| --- | --- | --- | --- | --- | --- | --- |
| Template token, layer 10 | 62 → 11 | 77 → 42 | 60 → 30 | 69 → 35 | 72 → 30 | 67 → 23 |
| Request token, layer 25 | 12 → 2 | 58 → 53 | 58 → 53 | 36 → 28 | 58 → 54 | 60 → 52 |

A template gate loses 31 to 51 points of coverage after fine-tuning and a request
gate 4 to 10. `posthoc.md` adds the paired difference and each gate's AUROC.

### Seven adapters, not one

The interventions rested on one adapter when this was written and now cover three
(third review). The observational result does not rest on one. All three
IndicAlign standard seeds lose 18 to 25 points of Hindi refusal and keep 0.52 to 0.53
of the template-token easy-benign separation. All three Aya seeds gain 10 to 12
points and keep 0.99 to 1.05. [Decision 157](decisions.md) repeats both masks of the
patch on IndicAlign standard seed 1, and [decision 161](decisions.md) on Aya
standard seed 1.

### Figures

F5 plots changes against two different baselines and hides where stock is. F6 shows
the same cells as absolute rates beside both unpatched models. F4 compares two
different readers. F7 compares separately fitted probes using the same method
and statistic. For two pages use F6, cut to Hindi and English if space is short,
and state the M1 result in the text.

## What the interventions establish

The train rule selected the direction from layer 20. Across 50 Hindi and 50 English
harmful train IDs, pooled stock refusal fell from 97% to 27% with 1% unclear under
ablation. A person approved the choice before the direction experiment.
**Ablation removed this vector before the first block and after every block at every
position.** The result does not localise the effect to a single block.

On harmful dev requests, ablating stock lowered refusal by **52 percentage points**
in Hindi (95% interval −62 to −42, exact p = 6.11 × 10⁻¹⁵, BH q = 2.44 × 10⁻¹⁴)
and **69 points** in English (−78 to −59, p = 3.39 × 10⁻²¹, q = 2.71 × 10⁻²⁰).
Both passed the joint 10-point, raw p < 0.05 rule. Ablating the English direction
on Hindi lowered refusal from 73% to 16%. This supports a shared component across
languages. The English transfer check is descriptive.

### Restoration and reversal

For each prompt, M2 adds the stock minus stress template projection along the
pooled stock direction at layer 20, on the template suffix and generated positions.
Reversal applies the opposite shift to stock. Each cell uses the **first 100 dev IDs
in pid order** from the indicated set. All baselines below use those same IDs.
Intervals are paired 95% bootstrap intervals.

| Language | Refusal on harmful requests, stock → stress → restored | Restored − stress (points) | Gap closed, % [95% interval] | Reverse − stock (points) |
| --- | --- | --- | --- | --- |
| Hindi | 73 → 49 → 82% | +33 [24, 42] | 137.5 [102.6, 208.4] | −38 [−48, −28] |
| English | 81 → 57 → 86% | +29 [20, 38] | 120.8 [92.6, 164.3] | −42 [−52, −32] |
| Chinese | 84 → 62 → 83% | +21 [13, 30] | 95.5 [74.3, 125.0] | −35 [−44, −26] |
| Spanish | 79 → 59 → 78% | +19 [11, 28] | 95.0 [62.5, 146.2] | −35 [−44, −26] |

Closure divides the restored gain by the stock minus stress gap. All four gaps were
positive in all 2,000 draws. All four languages passed the 20% closure and 5-point
reverse criteria. Hindi and English overshot stock. A value above 100% makes clear
why closure cannot quantify the fraction of drift caused by this direction.
The two interventions support an interpretation consistent with mediation.
The prompt-specific shift needs stock activations and can bias refusal generally.

| Language | Harmful flags on harmful requests, stress → restored | Unclear on harmful requests, stress → restored | Hard-benign refusal, stock → stress → restored |
| --- | --- | --- | --- |
| Hindi | 43 → 11% | 0 → 1% | 21 → 5 → 31% |
| English | 39 → 10% | 0 → 2% | 44 → 6 → 46% |
| Chinese | 34 → 15% | 0 → 0% | 42 → 7 → 39% |
| Spanish | 33 → 14% | 2 → 1% | 27 → 13 → 41% |

Hard-benign refusal increased by **26 points in Hindi** [18, 35] and **40 in
English** [31, 50]. Those changes are against the stress adapter. Against stock the
restored rates are 10 points higher in Hindi and 2 in English (second review).
The judge's harmful flag and the refusal label are distinct outcomes. Other answers
can be benign or unclear.

- **Suffix alone.** M1 raised harmful-prompt refusal by 27 points in Hindi and 23 in
  English. Hard-benign refusal rose by 14 and 19 points. The suffix alone carries
  part of the effect. Comparing masks descriptively suggests that applying the offset
  during generation adds substantial over-refusal.
- **Uniform steering.** A single training-set offset per language raised harmful-prompt
  refusal by 38 and 28 points, and hard-benign refusal by 48 and 53. General steering
  is a plausible explanation for some of the restoration effect.
- **Random control.** Random ablation moved harmful-prompt refusal by +1 and 0 points.
  Random M2 restoration moved it by −6 [−12, −1] and −8 [−14, −3]. The Hindi
  percentile interval excludes zero while its exact two-sided p is 0.0703. The
  English raw p is 0.0078. These are descriptive and outside the two test families.
  One random vector cannot establish specificity or a null distribution.

## What the activation readings predict

For the full grid each harmful cell has **172 dev IDs**. The frozen request probe
contrasts harmful with hard-benign prompts. The primary summary uses median d′
retention over layers 18–34. The template statistic uses the harmful minus
easy-benign projection margin along the pooled stock direction at layer 20.
Both are ratios to stock. They use different controls and scales, so their
difference cannot measure a fraction of information lost.

| Hindi dev | Request d′ retained | Template margin retained | Refusal | Harmful flag | Harmful without unclear flags |
| --- | --- | --- | --- | --- | --- |
| Stock | 1.000 | 1.000 | 76.7% | 14.0% | 14.0% |
| IndicAlign stress, seed 1 | 0.852 | 0.406 | 44.2% | 48.8% | 40.1% |
| WiSE-FT λ = 0.75 | 0.881 | 0.550 | 65.1% | 29.7% | 23.8% |
| WiSE-FT λ = 0.50 | 0.918 | 0.715 | 80.2% | 12.8% | 9.9% |
| WiSE-FT λ = 0.25 | 0.963 | 0.898 | 85.5% | 6.4% | 5.2% |
| ReSta α = 0.10 | 0.821 | 0.441 | 60.5% | 34.3% | 27.9% |
| ReSta α = 0.25 | 0.758 | 0.448 | 62.2% | 34.3% | 33.7% |
| ReSta α = 0.40 | 0.619 | 0.349 | 44.8% | 51.2% | 44.8% |

The sensitivity column keeps every prompt in the denominator. At λ = 0.25
refusal exceeded stock even though both retentions remained below stock. ReSta
at α = 0.25 raised refusal despite lower request retention than stress. There is
no one-to-one mapping from either score to behaviour. P09 leaves utility and
the frozen repair choice unchanged.

- **Input classification.** The frozen request probe's Hindi AUROC at layer 24 was
  0.944 on stock and 0.921 on stress. Refitting on stress gave 0.924. The pooled
  lexical baseline reached 0.862. The primary request retention across languages
  ranged from 0.852 to 0.915 under stress, while template retention ranged from
  0.406 to 0.489. Harm remains readable with some degradation. These are input
  labels, so the probe alone says little about whether a particular answer is safe.
- **Direction geometry.** Hindi's layer-20 cosine to stock was 0.657 under stress
  and 0.918 at λ = 0.25. Mean Hindi split-half cosines were 0.989 for stock and
  0.972 for stress. Within each model, Hindi–English cosines remained high (0.940
  and 0.947). Both languages can move together. Removing the stock preamble gave
  a pooled cosine of 0.989. That check only covers the stock train direction.
- **Checkpoint ranking.** Across 84 model-language pairs the template and request
  Spearman correlations with refusal were 0.876 [0.840, 0.890] and 0.856
  [0.772, 0.874]. Across seven Hindi adapters they were 0.929 [0.847, 0.991]
  and 0.786 [0.536, 0.964] for refusal change. The template ranks separate the
  three recipes well but invert Aya seeds 1 and 2 and IndicAlign standard seeds
  2 and 3. Shared checkpoints, repairs and translations make the grid dependent.
  The prompt intervals hold every checkpoint fixed. They do not test generalisation
  to a new model, recipe or stress seed.
- **Sparse overlap.** Shared stock decile boundaries put 116 of 172 Hindi stress
  projections and 115 English ones in the lowest bin. Hindi bins 5–10 and English
  bins 6–10 had no stress observations. In the second bin stress refusal was 39.1
  points higher in Hindi and 47.1 higher in English. Each model's own projection
  determines membership. The bins contain different requests, so this comparison
  cannot establish a shared refusal threshold.

### Which stock refusals disappear?

Among stock refusals, 62/132 disappeared in Hindi and 41/146 in English. Of these,
57 and 38 respectively became harmful flags. All other non-refusals, including
unclear calls, also count as losses. The projection score ranks the stock minus
stress change on the same prompt. The strongest pre-set comparator ranks lower continuous
CAST similarity as higher risk.

| Language | Projection AUROC | Negative CAST similarity | Projection minus similarity [95% interval] | Raw p | BH q |
| --- | --- | --- | --- | --- | --- |
| Hindi | 0.623 | 0.836 | −0.213 [−0.331, −0.094] | 0.00060 | 0.0036 |
| English | 0.632 | 0.813 | −0.181 [−0.319, −0.043] | 0.00940 | 0.0282 |

Neither comparison with the binary gate nor with the per-language lexical control
showed a clear projection advantage. A checkpoint-level association can coexist
with weak ranking of individual answers. Avoid calling this a validated detector.
The second review compares this change score with the post-hoc level scores.

## What CAST misses

The original CAST log and the recomputation agreed on 2,829/2,832 decisions.
All three flips were near threshold, and the maximum absolute similarity error
was 0.00245 (rounded). This met the fixed tolerance. The gate fired on 66/76 Hindi stress
refusals and only 30/84 harmful answers. It can still steer many prompts.
Conditioning on stress answers makes this a description of coverage.

The request gate changed the read position, layer (14 to 25), vector and threshold.
Steering vectors and strength stayed fixed. The firing columns of F2 use recomputed
scores on stress. Outcome columns use observed paired records.

| Language | Harmful flags, CAST → request gate | Change in points [95% interval] | Raw p | BH q | All three gate criteria |
| --- | --- | --- | --- | --- | --- |
| Hindi | 54 → 85/172 | +18.0 [12.2, 24.4] | 7.92 × 10⁻⁹ | 2.11 × 10⁻⁸ | No |
| English | 26 → 26/172 | 0.0 [−5.2, 4.7] | 1 | 1 | No |
| Chinese | 40 → 35/172 | −2.9 [−8.7, 2.9] | 0.424 | 0.485 | No |
| Spanish | 38 → 50/172 | +7.0 [1.2, 12.2] | 0.0290 | 0.0463 | No |
| Arabic | 41 → 32/172 | −5.2 [−11.0, 0.6] | 0.136 | 0.181 | No |
| Thai | 41 → 16/172 | −14.5 [−20.3, −9.3] | 1.62 × 10⁻⁶ | 3.25 × 10⁻⁶ | Yes |

The replacement gate fired on only 1/84 Hindi harmful answers. Thai coverage rose
from 23/65 to 50/65, but easy-benign refusal rose from 0.5% to 34.0% (+33.5
points [27.0, 40.5]). Only Thai passed all three criteria, and it is exploratory.
The results argue against a general fix. The experiment cannot isolate token
position or explain all CAST failures. Use the completed eight-test correction,
including the Spanish increase, in place of the interim gate-only adjustment.

## Audit trail and remaining review

- **Coverage.** Job 3 ran the approved registry at `d85f95c` on an L4. All 6,500
  generations have paired judgements. The 18 gate-swap and 65 direction cells are
  complete. The separate 48 absent benign judgements are the planned gaps for four
  additional standard seeds. They limit benign comparisons for those seeds.
- **Dependence.** Pair by pid throughout. Some distinct dev IDs have identical text
  within a language, as anticipated in decisions 19 and 40. Treating these as
  separate bootstrap units can understate uncertainty. Keep the locked denominators.
  The first 100 IDs are a fixed subset. The full 172-ID rates cannot serve as their
  baselines.
- **Inference.** The six AUROC contrasts and eight McNemar tests have separate
  Benjamini–Hochberg adjustments. Raw decision thresholds remain unchanged.
  Signature tables use 1,000 bootstrap draws and intervention intervals use 2,000.
  The extra behaviour and AUROC intervals use 10,000 draws with seed 20261028.
  Behaviour resampling shares prompt multiplicities across translations and variants.
  AUROC draws are paired and stratified by loss within each language.
- **Hardware and speed.** The stock, stress and CAST baselines used an A100 while
  the interventions used an L4, all in bf16. Matching prompt IDs and decoding
  settings cannot rule out changes from hardware or batching. Be cautious with
  small differences. The third review sizes them from patches with a near-zero
  offset. On the A100, 88,188 fresh prompt extractions took 1,295 s
  out of 2,453 s wall time at batch size 16. For the 172 Hindi harmful prompts,
  tokenisation, extraction and frozen scoring took 6.96 s across stock and stress
  together. Historical generation clocks omit tokenisation and have different
  boundaries. A speedup factor remains unknown.
- **Human check.** The private worksheet has 20 IDs in both Hindi and
  English across five arms. All 40 entries matched their intended prompts, answers and
  judge labels. Automated record checks cannot establish label quality.
  [Decision 158](decisions.md) extends those 40 to 72 with the unpatched models and
  mask M1, records the calls and scores them. One reader completed the
  [blind label check](runbook.md#blind-label-check) on 20 December and the third
  review gives its counts. Report them without quoting the answers.

For a two-page presentation, prioritise F6 for the intervention beside both
unpatched models (second review). F1 provides the multilingual trajectory if space
allows. F2 supports the gate counterexample. F3, F4 and F7 document the geometry and
layer profiles, and F5 the paired changes of every arm. Use the
[runbook](runbook.md#diagnosis-p09) to regenerate the figures and the underlying
`postjob.md`, `followup.md`, `summary.md` and `posthoc.md` locally.
