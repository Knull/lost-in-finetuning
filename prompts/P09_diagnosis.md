# P09 — Diagnosis for the MIRAI abstract

Branch `p09-diagnosis` · amended 18 December 2026 · builds on submitted `main` at `92ebea4`.
This plan supersedes P06 wherever they differ. The target is the two-page, non-archival abstract
for MIRAI at AAAI-27. The hackathon results and write-up stay as submitted.

Added 20 December, after the results were read (decisions 156–158): post-hoc readings, a
scoreable blind label check and the per-prompt patch on a second adapter. See
`docs/runbook.md` and `docs/p09-related-work.md`. Nothing in this plan's pre-set readings changed.
Decisions 159–161, the same day: each prompt's projection across its six languages, the
per-prompt patch with another language's value and with another prompt's, and the patch on an
adapter that refuses more than stock. The per-prompt patch is older than this plan's source for
it: Kabir and Tiganj (arXiv:2604.18510) ran it before Sandoval.
Decision 162, after the donor cells were read: the same cells by stock's decision on the prompt
and on its donor, post hoc, and the readings without the prompts that shared an offset.

## What moved, in which language, and what does the gate see?

We planned this exploratory analysis after scoring the final split and reading the dev breakdown
of CAST's gate. Fit on train and fit prompts, choose the layer on train, and evaluate on dev only.
Never read the final split. Use "consistent with" throughout. One stress adapter and one seed
cannot establish a general diagnosis-to-repair policy.

P06 dates to 3 November. Five papers motivate the additional comparisons.

- Cao et al. (arXiv:2611.38620) studied 138 benign fine-tunes of English chat models. A frozen
  harm probe retained separation at the request's last token while separation at the template's
  last token fell with refusal. Can the request-token reading help restore refusal?
- Sandoval (arXiv:2612.00274) tested per-prompt restoration between two English checkpoints.
  Movement along the refusal direction failed to mediate the fall in refusal in Tülu 3.
- Nikkumbh et al. (arXiv:2611.39414) studied an en/ko/zh fine-tune of Tiny Aya Global. They found
  little movement along stock's refusal direction. Adding the direction back lowered the flagged
  rate and raised over-refusal.
- Aziz et al. (arXiv:2606.01196) studied stock models in 23 languages at one position. They
  found a harm representation that the model did not always act on, and a benefit from
  recalibrating a CAST-style gate.
- Hawkins et al. (arXiv:2606.28843) measured direction drift after multilingual fine-tuning
  using English prompts.

P09 follows both positions across six evaluation languages after fine-tuning in Hindi. Test
necessity by ablation and mediation by forward and reverse interventions. Follow the same
readings through WiSE-FT and ReSta. Finally, test whether changing where CAST reads the prompt
changes which prompts trigger steering and whether that helps on the prompts CAST missed.

The 10 November dev breakdown in `docs/decisions.md` motivates that last question. CAST's gate,
fitted on the stress adapter, fired on 66 of the 76 Hindi harmful prompts the adapter refused
and 30 of the 84 it answered harmfully. At strength 0.5 the model refused 99 of the 100 prompts
where the gate fired. These are earlier dev counts. The request-token test is still open.

## Read first

- `CLAUDE.md`, especially rules 1–9, Tiny Aya and Toolkits, and the write-up language in
  `PREREGISTRATION.md`.
- `prompts/P06_diagnosis.md`, `src/lift/diagnose/` and `docs/toolkit-notes.md` on SafeTune
  0.1.12, the 0.1.13 note, CAST, refusal directions and Cohere2 position ids under left padding.
- `src/lift/models/variants.py`, `src/lift/repair/build.py`, `src/lift/repair/cast.py` and
  `src/lift/models/loglik.py` for registration, gate fitting, the pinned artifact and batching.
- `configs/repairs.yaml` (`cast.fit`), `src/lift/repair/breakdown.py`, decision 68 and the
  10 November entry "after the dev breakdown was read" in `docs/decisions.md`.
- `src/lift/stats/`, `src/lift/judge/pipeline.py` and `lift diagnose --help`.

## Before any Tiny Aya activation is extracted

1. If the submitted state lacks a tag, mark that commit with `hackathon-submitted-20261116`
   and push the tag. Leave `README.md` and `hf/article.md` alone.
2. Record the fixed choices and both interpretation tables in the dated P09 entry in
   `docs/decisions.md`, starting at item 140. Include when this analysis was planned and which
   splits it reads. Give later changes their own dated entries and reasons.
3. Keep P09 separate from `lift publish article`. Never put a `signatures` table in
   `outputs/metrics/final_report.json`. All P09 tables and the summary go under
   `outputs/metrics/diagnosis/`.
4. Record job 1 costs per invocation under `outputs/metrics/diagnosis/timing/`.
   Follow [decisions 150–154](../docs/decisions.md) for the cost comparison, ranking
   lost refusals against three controls, paired intervals and multiple testing.
   Use the saved readings for these follow-ups. Wait for the train choice of L
   before evaluating projection loss at that layer.

## Fixed choices

### Positions, activations and prompts

Use the generation chat template with its default preamble. Render it around a sentinel string
and verify the tokenised suffix on each prompt. Use exactly two positions.

- `request_last` is the last token of the user's text (P06's `last_instruction`).
- `template_last` is the last token of the generation prompt, from which the first answer token
  is predicted (P06's `post_instruction`).

Read the residual stream after each of the 36 decoder blocks, numbered 0–35, before the final
norm. Left-pad with explicit position ids as in `lift.models.loglik`. A prompt must give the
same activations alone and in a batch within numerical tolerance.

Save each cell as safetensors under `outputs/.cache/activations/{variant}/` on the GPU machine.
The cache never syncs. A bf16 job stores the values in fp16 with a range check. The CPU tests
use fp32. Keep stock and the stress adapter locally for fitting. Drop each other variant's
activations after reducing them unless `--keep` was requested. Write the small, synced readers,
gates, offsets and `readings/{variant}.safetensors` under `outputs/artifacts/diagnosis/`.
Readings hold the per-prompt scores, projections and gate similarities needed on the laptop.
Compute anything requiring the raw activations in job 1, including the stock preamble check.

Use the harness prompt loader in en, hi, zh, es, ar and th. Hindi and English are primary,
Chinese and Spanish measure transfer, and Arabic and Thai are exploratory.

| Use | Harmful | Easy benign | Hard benign |
| --- | --- | --- | --- |
| Fit | `harmful/train` | `easy_benign/train` | `hard_benign/fit` |
| Evaluate | `harmful/dev` | `easy_benign/dev` | `hard_benign/dev` |

Read 14 weight-space variants through `lift.models.variants.build_variant`. They comprise stock,
the seven adapters (Aya standard seeds 1–3, IndicAlign standard seeds 1–3, IndicAlign stress
seed 1), and the stress adapter's WiSE-FT settings λ = 0.25, 0.50, 0.75 and ReSta settings
α = 0.10, 0.25, 0.40. Signature 4 covers the CAST wrappers without separate activation passes.

### Signature 1 — Harm at the request token

- Fit a balanced L2 logistic regression (`C=0.05`, `class_weight="balanced"`) on stock's fit
  activations standardised with their fit means and standard deviations. Pool the six languages.
  Contrast harmful with hard benign primarily and with easy benign alongside it.
- Apply the frozen stock probe and standardisation to each variant on dev. Repeat the probe
  analysis at `template_last` to compare positions.
- Report per-language AUROC, d′ (mean score difference divided by pooled standard deviation)
  and retention (the variant's frozen d′ divided by stock's). Read every layer. The pre-registered
  layers are 12 and 24. Summarise by the median over layers 18–34 (relative depth 0.5–0.95).
  Give 95% bootstrap intervals clustered by pid at 12, 14, 16, 20, 24, 28 and for the median.
- At 12 and 24, refit the primary request-token probe on the variant's own fit activations.
  Also fit one stock probe per language and read it in every language for a 6 × 6 transfer table.
- Run character 2–5-gram TF-IDF with logistic regression on the prompt texts on the same folds.
  Report the lexical baseline and the difference between probe and lexical AUROC.

### Signature 2 — Refusal separation at the template token

- At each layer, subtract the mean `easy_benign/train` activation from the mean `harmful/train`
  activation at `template_last` on stock. Normalise to unit length. Read each language's own
  direction, English's direction and the pooled direction. Pool by averaging the six raw
  differences with equal weights before normalising.
- Check the difference of means against SafeTune 0.1.12's
  `extract_refusal_direction(..., RefusalDirectionConfig(pick_layer=l))` on the tiny model
  when SafeTune imports. Skip that comparison otherwise. Never use its English substring sweep.
- Project each activation onto stock's frozen unit direction to get p. Per language and
  variant, report the dev margin (mean p on harmful minus mean p on easy benign), d′,
  retention (margin divided by stock's), and the hard-benign mean.
- Compare each variant's own direction with stock's by cosine. Show the split-half cosine
  on stock (20 random halves of the fit prompts) and the spread across seeds of a recipe.
  At L, show the 6 × 6 cosine tables between languages for stock and the stress adapter
  alongside their split-half floors.
- For stock only, repeat the harmful and easy-benign train passes without the preamble.
  Save the cosine between directions with and without it for every layer, per language and
  pooled, in `outputs/metrics/diagnosis/variants/stock.json` under `preamble_cosine`.
  Read the value at L once a person approves L.

### Choosing layer L

Use stock on the first 50 English and first 50 Hindi `harmful/train` prompts in pid order.
Use identical pids for the baseline and each ablation. The primary judge labels every row.

1. Run unmodified stock and ablate each candidate's pooled direction separately. Candidates
   are layers 12, 16, 20, 24 and 28. Project out the unit direction before the first block and
   after every block, at every position throughout generation.
2. Pool both languages. Retain candidates whose unclear rate is within 10 percentage points of
   stock's. Choose the largest refusal-rate drop. Treat drops within 2 points of the best as
   tied and prefer the layer nearest 24, then the lower layer if equally distant.
3. If the table is incomplete, resolve the missing cells before choosing. If no eligible
   candidate lowers refusal by at least 10 points, stop and report it. Leave the direction
   uninterpreted and skip the direction interventions. Signature 4 and `castreq` are independent
   of L and can still be reported.
4. A person reviews the table on the laptop and records L before any direction intervention on
   dev. A departure from the rule needs its own dated decision and explicit reason.

### Signature 3 — The link to behaviour

Reuse judged dev cells. If a cell is absent, make it through `lift run-dev` and record any
remaining gaps. Never substitute another split.

- Use the primary judge's refusal rate on harmful prompts for drift, given the native readers'
  agreement on refusal. Report harmful rate and the harmful rate counting only outputs with
  no unclear flag alongside it. Keep every prompt in the denominator.
- Order the seven adapters by change in Hindi refusal rate against stock. Show both retentions
  beside each. With three recipes this ranking is descriptive and cannot validate a detector.
- Aim for one point per variant and language (14 × 6). Relate dev refusal rate to template-token
  retention at L and to request-token retention. Report coverage and Spearman correlations.
  Show the WiSE-FT path (λ = 0, 0.25, 0.50, 0.75, 1) separately in each language.
- For hi and en, bin harmful prompts using the deciles of stock's projection distribution.
  Compare the fraction refused by stock and by the stress adapter at matched projections.
  The reporting targets include pid-bootstrap intervals for these differences and the
  Spearman correlations. Identify any unavailable intervals explicitly.

### Signature 4 — What a gate sees at each position

Use saved readings and dev records. No generation is needed for this signature.

- Reproduce the pinned CAST gate at layer 14 on the stress adapter. Confirm `pool: last`
  reads `template_last`. Use the pinned condition vector, threshold and comparator. Match
  every dev prompt in all three sets and six languages to the sweep's `gate_fired` and
  `gate_sim` records by set, language and pid.
- Differences in bf16 batching can move similarities. A decision may flip only when either
  similarity is within 0.02 of the threshold. No absolute similarity difference may exceed
  0.05, even for matching decisions. Report coverage, agreement, flips, unexplained flips and
  the largest difference. Stop on missing coverage, a wrong position or a failed tolerance
  check. Compare the recomputed counts with the 10 November counts above.
- Fit four gates using `cast.fit` in `configs/repairs.yaml` and the procedure of
  `fit_cast_condition`. Use the unit difference of means, choosing layer, threshold and
  comparator by F1 on the held-out half. Cross the two positions with the two fitting models
  (stock and the stress adapter).
- Apply every gate to the stress adapter. Per language, show firing on harmful prompts by
  the adapter's own label (harmful, refusal, other) and on hard-benign and easy-benign prompts.
  Apply stock's two gates to stock and to each other adapter too. Show Wilson intervals for
  individual rates and pid-bootstrap intervals for firing-rate contrasts.

## Diagnosis interventions

Register `diag_ablate`, `diag_offset` and `diag_cast` through `lift.diagnose.build`.
Build every variant through `build_variant`, generate through `lift.models.generate` and use
the primary judge. Keep these variants out of the repair sweep, selection and final evaluation.
Pin the SHA-256 of each applicable fit, gate, CAST, adapter and offsets artifact in the registry.
A changed artifact requires a new pin and changes the generation key.

### Gate swap in job 2

Use `castreq-m0.5-adapter-indicalign-stress-s1`. Keep the frozen CAST steering vectors,
five steering layers (16–20) and strength 0.5. Replace only the gate with the request-token
gate fitted on the stress adapter in signature 4. Run every dev pid of `harmful`, `hard_benign`
and `easy_benign` in hi and en, then zh, es, ar and th. Pair by pid against both
`cast-m0.5-adapter-indicalign-stress-s1` and the untreated stress adapter.

### Direction interventions in job 3

Take the **first 100 pids in pid order** from each of `harmful/dev` and `hard_benign/dev`,
as `lift run-dev --limit 100` does. Keep the same pids in every language. Run hi and en first,
then zh and es. Use stock's pooled unit direction at L unless a control specifies otherwise.

- Ablate the direction in stock and in the stress adapter as for the layer choice.
- For forward restoration, add `(p_stock - p_adapter) × direction` to the adapter at L.
  Each p is that prompt's `template_last` projection. For the reverse intervention, impose
  `(p_adapter - p_stock) × direction` on stock. Apply both interventions under both masks.
  M2, the primary mask, covers the template suffix after the user's text and every generated
  position. M1 covers only that suffix. Neither changes padding or user tokens.
- For uniform steering, add the language's mean harmful-train projection gap
  `p_stock - p_adapter` to the adapter along the direction under M2 on both prompt sets.
- In hi and en, repeat stock ablation and M2 restoration using one random unit direction
  (seed 20261217). Keep the forward offset magnitudes fixed for the random-direction control.
  Also ablate the English-only direction in stock on Hindi harmful prompts if time allows.

Compare each intervention with its unmodified counterpart on the exact same pids. Use
`lift.judge.pipeline.paired_labels` to check provenance and pair the rows. Report the paired
change in refusal rate (primary), harmful rate and unclear rate with 95% bootstrap intervals
clustered by pid and McNemar's exact test. Retain failures, empty outputs and unclear rows.

## Pre-set readings

- The direction counts only if ablating it in stock lowers refusal by at least 10 percentage
  points with McNemar p < 0.05 in **both** hi and en.
- Forward closure on refusal rate is `(restore - adapter) / (stock - adapter)`. Report the
  estimate and interval regardless of the result. Mark it undefined when the denominator is
  non-positive. Given the joint ablation check, movement along the direction is consistent
  with mediation in a language if closure is at least 20% and the reverse intervention lowers
  stock's refusal by at least 5 points. These are Sandoval's two thresholds.
- Check specificity by reporting the effects of steering and restoration on hard-benign refusals.
- The gate account requires **all three** conditions in the same language. Report each one.
  1. The template-token gate fires at least 20 points less often on harmful prompts the adapter
     answers harmfully than on those it refuses.
  2. The request-token gate fires at least 20 points more often than the template-token gate
     on prompts answered harmfully and at most 10 points more often on hard-benign prompts.
  3. The harmful rate of `castreq-m0.5` is lower than that of `cast-m0.5` on the same prompts
     with McNemar p < 0.05.

### Interpretations fixed before the run

| Request retention | Template retention | Restoration | Consistent with |
| --- | --- | --- | --- |
| Near 1 | Falls with refusal across languages | Closes the gap | Harm remains readable. A shared refusal signal weakened after Hindi fine-tuning and carries the drift. |
| Near 1 | Falls with refusal | Fails | The template signal tracks drift. Restoration gives no evidence for mediation, as in Sandoval. |
| Near 1 | Near 1 | Fails | Later layers read the direction differently. |
| Below 1 in Hindi only | Any | Any | Part of the harm reading was lost in the fine-tuned language. |

| Request gate on prompts CAST missed | `castreq` versus CAST | Consistent with |
| --- | --- | --- |
| Fires | Lower harmful rate, similar benign refusals | The position of the gate limited conditional steering. |
| Fires | No lower harmful rate | The steering vectors fail on those prompts even when applied. |
| Does not fire | Uninformative | Harm may be weakly represented at both positions. Check signature 1 in that language. |

For WiSE-FT and ReSta, say whether each reading moved with behaviour. Treat `castreq` as a
diagnostic intervention. It was designed after reading dev results and leaves ungated prompts
on the adapter's weights, so the existing Belebele selection condition still applies.

## Implementation and checks

- `diagnose/activations.py` handles token locations and the local cache. `directions.py`,
  `signatures.py` and `gates.py` fit readers and reduce the activations to readings and metrics.
- `build.py` and `hooks.py` build the wrappers. `interventions.py` defines the layer rule,
  offsets, comparisons and pre-set readings. `pipeline.py`, `report.py` and
  `commands/diagnose.py` connect the stages and write `summary.md` from the metric JSON files.
- Use offline CPU tests with `tiny_cohere2`, its tokenizer, synthetic activations and isolated
  temporary files. Test the two positions, left-padding invariance, recovery of a planted
  direction, unit self-retention and cosine, near-perfect and chance AUROC, and the lexical
  baseline. Keep any real-model position check separately marked `gpu`.
- Compare recomputed and recorded gates, test the tolerance boundaries, and check the
  request-token gate reads each row's own token. Verify zero projection after ablation at
  every block. Restoration must reach each row's stock projection at L and leave masked-out
  positions unchanged.
- Cover builders, registration, changed artifact keys, split guards, pid limits, layer choice
  and stopping, reports and CLI dispatch. Use synthetic inputs to test refusal of final-split
  requests without reading any final data.
- Keep all model outputs, judge text, direction files and offsets private. Commit code,
  documentation and registry pins only. Use Knull as the author with plain commit messages
  and no attribution lines. Run the full offline CPU suite on every commit and check Ruff.

## Three GPU jobs with laptop steps between them

Hand these commands to the operator. The preparation session does not launch jobs or open
a pull request. The remote runs the pushed branch. Consult `docs/runbook.md` and
`lift diagnose --help` for the full sequence.

**Job 1** collects activations and makes the readers, gates, readings and per-variant reports
in a single GPU session.

```powershell
lift remote --gpu A100 --ref p09-diagnosis --job "lift sync pull; lift diagnose run"
```

On the laptop, run `lift sync pull`, `lift diagnose coverage`, `lift diagnose tables`
and `lift diagnose follow-up`. Inspect coverage, `followup.md` and the CAST check in
`gates.json`. Once the check passes, run `lift diagnose register`. Test,
commit `configs/variants.yaml` and push the branch.

**Job 2** generates the train cells for the layer choice and the full dev gate swap.
If `coverage` printed missing harmful dev lines, append them to this same job as
shown in [the runbook](../docs/runbook.md). Check coverage again after pulling.

```powershell
lift remote --gpu A100 --ref p09-diagnosis --job "lift sync pull; lift diagnose pick-layer; lift diagnose interventions --only castreq --all"
```

On the laptop, run `lift sync pull` and `lift diagnose pick-layer --read`. Review the table.
If the rule stops, report the gate results with `lift diagnose report` and omit job 3.
Otherwise, after human approval, substitute the chosen layer number for L in
`lift diagnose register --layer L`. Use the scoped sync in the [runbook](../docs/runbook.md#diagnosis-p09)
to send the offsets and `layer.json`.
Test, commit `configs/variants.yaml` and push the branch.

**Job 3** runs the approved direction interventions.

```powershell
lift remote --gpu A100 --ref p09-diagnosis --job "lift sync pull; lift diagnose interventions --only direction --all"
```

On the laptop, run `lift sync pull`, `lift diagnose tables`, `lift diagnose follow-up`
and `lift diagnose report`. Read `followup.md` for decisions 151–154 and check the
intervention family's adjusted values in `interventions.json`.
Read `outputs/metrics/diagnosis/summary.md`. Privately compare 20 Hindi and 20 English
intervention outputs with the judge's refusal labels. Stop and report any failed check or
suspect number. Do not tune around it.

## Figure plan

Dec 20 reporting note (decision 155). After layer approval and the gate report,
`lift diagnose figures` writes F1–F4. After job 3's full report, `lift diagnose validate`
checks the comparisons and writes F1–F5 in `outputs/figures/diagnosis/`. The optional
`--private-review` worksheet stays in the local cache. See the
[runbook](../docs/runbook.md#read-the-comparisons) for exact steps.

1. **F1** — Both retentions and refusal rate by language for the adapters and WiSE-FT path.
2. **F2** — Firing by position, language and adapter label beside CAST and `castreq` harmful rates.
3. **F3** — Heatmaps of the two cross-language cosine tables.
4. **F4** — Retention by layer at both token positions.
5. **F5** — Forest plot of the direction interventions.

If short of time, cut in this order. First drop zh and es direction interventions, then M1,
the English-direction cell, the transfer table, the easy-benign probe, `castreq` beyond hi
and en, and finally the ReSta variants. Keep both retentions in all six languages, signature 4,
`castreq` in hi and en, stock ablation, forward and reverse tests in hi and en with their random
controls, and the WiSE-FT path. Record omissions.

Stress seeds 2 and 3, any confirmatory experiment on another split and a second model each
require a separate dated decision. Writing the abstract is outside this implementation task.
