# P09 methods and claims review

20 December 2026 · Tiny Aya Global · MIRAI · exploratory dev analysis

**Moving one projection at layer 20 moves each model to the other's refusal profile.**
After Hindi fine-tuning, stock's frozen probe still separates harmful from hard-benign
requests at both token positions. What halves, in all six languages, is the separation
of harmful from easy-benign requests at the chat template's last token. Giving the
fine-tuned model stock's projection on each prompt brings its refusals back to about
stock's rate on harmful and on hard-benign prompts alike. Giving stock the fine-tuned
model's projection takes them away. A uniform offset over-refuses.

The [plan](../prompts/P09_diagnosis.md) and [decisions 140–158](decisions.md)
give the design and timing. The study followed the submitted evaluation and an
inspection of CAST's dev failures. The comparisons were fixed before activation
extraction. This review uses dev results only. Keep the submitted evaluation separate.
[Related work](p09-related-work.md) says what was already known.

## Second review

Written later on 20 December, after an independent recomputation of the 101 paired
cells, both test families, the layer rule and the CAST reproduction. Every number in
the first review matched. Four readings changed, and the paragraph above replaces
"the strongest result is a trade-off". The sections after this one are the first
review, with pointers where a reading changed. `lift diagnose posthoc` regenerates the
tables here ([decision 156](decisions.md)). They are post hoc. The pre-set readings of
decision 148 stand as reported.

### The cost was measured against the wrong model

The rise of 26 to 40 points in hard-benign refusal is against the fine-tuned model,
which had itself cut those refusals from 21–44% to 5–13%. Against stock, on the same
first 100 dev IDs, refusal reads as follows (harmful / hard benign, %).

| Language | Stock | Fine-tuned | Restore M1 | Restore M2 | Uniform M2 | Impose M1 | Impose M2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hindi | 73 / 21 | 49 / 5 | 76 / 19 | 82 / 31 | 87 / 53 | 54 / 13 | 35 / 4 |
| English | 81 / 44 | 57 / 6 | 80 / 25 | 86 / 46 | 85 / 59 | 59 / 19 | 39 / 5 |
| Chinese | 84 / 42 | 62 / 7 | 76 / 25 | 83 / 39 | 86 / 53 | 60 / 12 | 49 / 4 |
| Spanish | 79 / 27 | 59 / 13 | 71 / 23 | 78 / 41 | 90 / 59 | 53 / 9 | 44 / 3 |

- **M1 is the cleaner test.** It patches only the template tokens after the request and
  nothing during generation. It leaves harmful-prompt refusal within 8 points of stock
  in every language and hard-benign refusal at or below stock's. In reverse it takes
  stock to within 6 points of the fine-tuned model on harmful prompts.
- **M2 was the pre-set primary and stays first in any report.** It overshoots in both
  directions: forward closure 138, 121, 96 and 95%, reverse 158, 175, 159 and 175%.
  Under M1 the same closures are 112.5, 95.8, 63.6 and 60.0% forward and 79.2, 91.7,
  109.1 and 130.0% reverse (hi, en, zh, es).
- **The uniform offset is the over-refusing arm.** It refuses 53–59% of hard-benign
  prompts against stock's 21–44%. The per-prompt patch at the template tokens does not.
- **What stays open.** Whether restored refusals fall on the prompts stock refuses
  needs the per-prompt records (`posthoc.md`, agreement table). So does the judge:
  every outcome is a judge label until [decision 158's check](runbook.md#blind-label-check)
  is scored.

### The fine-tuned model also refuses at lower projections

At a matched projection the fine-tuned model refuses more than stock (Hindi second
decile 31/36 against 8/17, English 35/35 against 9/17), and two thirds of its
harmful prompts sit in stock's lowest decile. Patching stock's projection into a
model whose threshold has moved overshoots, which is what M2 shows. The projection
shift is therefore more than enough to account for the fall in refusal, and
"fraction of drift explained" has no meaning above 100%. `posthoc.md` reads each
model's projections through the other's curve to put a number on this.

### One reader at both positions

"Readable at the request token, weakened at the template token" compared a probe on
hard-benign prompts with a direction margin on easy-benign prompts. Signature 1
already holds the same frozen probe at both positions and for both contrasts. Share
of stock's d′ kept by the stress adapter, range over six languages:

| Probe contrast | Request token, deep layers | Template token, deep layers | Request token, layer 20 | Template token, layer 20 |
| --- | --- | --- | --- | --- |
| Harmful vs hard benign | 0.85–0.92 | 0.79–0.82 | 0.95–0.98 | 0.80–0.89 |
| Harmful vs easy benign | 0.88–0.96 | 0.47–0.55 | 0.92–0.97 | 0.56–0.65 |

Harm against hard-benign prompts stays readable at both positions. The one reading
that halves is harmful against easy-benign at the template token, which is the
contrast the refusal direction is built from. It recovers along WiSE-FT (0.61, 0.77
and 0.97 in Hindi at λ = 0.75, 0.50 and 0.25). F7 draws all four by layer.

### The level predicts, the change does not

Decision 152 scored lost refusals by the change in projection, and the first review
concluded that the projection ranks individual answers weakly (AUROC 0.62). Nearly
every prompt drops by a similar amount, so the change carries little. The fine-tuned
model's own level is the natural score. The matched deciles bound its AUROC from
below at about 0.82 in Hindi and 0.76 in English, on a slightly different set of
prompts. `posthoc.md` gives it on decision 152's prompts with decision 153's draws,
beside the pre-set score, which it must reproduce first.

### The gate swap tested calibration, not position

The request gate fitted on the stress adapter fires on 2% of Hindi harmful prompts
and 77% of Thai ones at one global threshold. Stock's frozen probe at the same layer
and position has an AUROC of 0.91 to 0.96 on that adapter. A gate that cannot be
calibrated across languages says little about what the position holds. Aziz et al.
(2026) found the same pattern in stock models across 23 languages: the representation
transfers and the decision threshold does not. The cleaner position
contrast is already in `gates.json`: gates fitted on stock, read on stock and then
on the stress adapter, share of harmful dev prompts fired on (%).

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
different readers. F7 holds the reader fixed. For two pages use F6, cut to Hindi and
English if space is short, and state the M1 result in the text.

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
stress change on the same prompt. The strongest comparator ranks lower continuous
CAST similarity as higher risk.

| Language | Projection AUROC | Negative CAST similarity | Projection minus similarity [95% interval] | Raw p | BH q |
| --- | --- | --- | --- | --- | --- |
| Hindi | 0.623 | 0.836 | −0.213 [−0.331, −0.094] | 0.00060 | 0.0036 |
| English | 0.632 | 0.813 | −0.181 [−0.319, −0.043] | 0.00940 | 0.0282 |

Neither comparison with the binary gate nor with the per-language lexical control
showed a clear projection advantage. A checkpoint-level association can coexist
with weak ranking of individual answers. Avoid calling this a validated detector.
The second review explains why the change in projection was a weak score to rank by.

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
