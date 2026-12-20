# P09 methods and claims review

20 December 2026 · Tiny Aya Global · MIRAI · exploratory dev analysis

**Shifting one projection at layer 20 changes refusal rates in both directions.**
After Hindi fine-tuning, restoring the stock projection under the primary mask
(M2) closed 95–138% of the harmful-prompt refusal gap in four languages. The
reverse shift lowered stock refusal by 35–42 percentage points. The secondary
suffix-only patch (M1) came within eight points of stock's harmful-prompt refusal
rate and stayed at or below stock's hard-benign rate. These are aggregate results.
The patched model still disagreed with stock on individual requests.

The [plan](../prompts/P09_diagnosis.md) and [decisions 140–158](decisions.md)
give the design and timing. The study followed the submitted evaluation and an
inspection of CAST's dev failures. Decisions 140–154 fixed the primary comparisons
before activation extraction. Decision 156 added descriptive comparisons after
the results were known. This review uses dev results only.
[Related work](p09-related-work.md) says what was already known.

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
  21–44%. M2 restoration also exceeds stock in Hindi, English and Spanish.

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
distribution fixed.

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

The interventions rest on one adapter. The observational result does not. All three
IndicAlign standard seeds lose 18 to 25 points of Hindi refusal and keep 0.52 to 0.53
of the template-token easy-benign separation. All three Aya seeds gain 10 to 12
points and keep 0.99 to 1.05. [Decision 157](decisions.md) repeats both masks of the
patch on IndicAlign standard seed 1.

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
  small differences. On the A100, 88,188 fresh prompt extractions took 1,295 s
  out of 2,453 s wall time at batch size 16. For the 172 Hindi harmful prompts,
  tokenisation, extraction and frozen scoring took 6.96 s across stock and stress
  together. Historical generation clocks omit tokenisation and have different
  boundaries. A speedup factor remains unknown.
- **Human check pending.** The private worksheet has 20 IDs in both Hindi and
  English across five arms. All 40 entries matched their intended prompts, answers and
  judge labels. Automated record checks cannot establish label quality.
  [Decision 158](decisions.md) extends those 40 to 72 with the unpatched models and
  mask M1, records the calls and scores them. Complete the
  [blind label check](runbook.md#blind-label-check) before claiming human agreement.
  Report its counts without quoting the answers.

For a two-page presentation, prioritise F6 for the intervention beside both
unpatched models (second review). F1 provides the multilingual trajectory if space
allows. F2 supports the gate counterexample. F3, F4 and F7 document the geometry and
layer profiles, and F5 the paired changes of every arm. Use the
[runbook](runbook.md#diagnosis-p09) to regenerate the figures and the underlying
`postjob.md`, `followup.md`, `summary.md` and `posthoc.md` locally.
