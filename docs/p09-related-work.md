# P09 related work and what is new

20 December 2026 · for the two-page MIRAI abstract · checked against arXiv, the ACL
Anthology and conference pages on this date

The field moved fast between June and December 2026. Most single observations in P09
have a close precedent, several from the last eight weeks. No paper found combines
them the way P09 does. This page says which is which, so the abstract claims the
right things. Findings are in [the review](p09-review.md).

## What is already known

Do not present any of these as a finding of this work. Cite them and build on them.

| Statement | Shown by | Setting |
| --- | --- | --- |
| Benign fine-tuning erodes refusal | Qi et al. (2023) | aligned chat models |
| It does so unevenly across fine-tuning and evaluation languages | Hawkins et al. (2026) | Llama-3.2, Qwen3, Gemma-3, nine languages |
| It does so on Tiny Aya Global, in a language absent from training, and the guard overstates it | Kang et al. (2026) | en/ko/zh fine-tune, three seeds, native readers |
| Refusal is carried by one direction that can be ablated or added | Arditi et al. (2024) | 13 chat models |
| That direction transfers across languages | Wang et al. (2025); disputed by Zhang (2026) | 14 languages; 10 languages, two models |
| Harmfulness is read at the request's last token and refusal at the template's last token | Zhao et al. (2025) | jailbreaks and adversarial fine-tuning |
| Safety behaviour is anchored in the template region | Leong et al. (2025) | aligned chat models, jailbreaks |
| After benign fine-tuning a frozen harm probe keeps its separation at the request token while the template-token reading drifts with compliance | Cao et al. (2026) | 138 fine-tunes of eight chat models |
| Harmfulness stays decodable where refusal fails, and the decision threshold is what fails to transfer | Aziz et al. (2026) | stock models, 23 languages |
| Easy negatives overstate that. With hard negatives the representation itself degrades in low-resource languages | Balani and Panda (2026) | nine languages |
| Patching a clean model's activations into a fine-tuned one restores refusal | Guo et al. (2026); Lee et al. (2026) | full hidden state |
| Moving each prompt's coefficient on the base model's refusal direction to the base model's own value repairs abliteration, partly repairs harmful RLVR and leaves harmful SFT essentially unaffected | Kabir and Tiganj (2026) | Qwen2.5-7B, Llama-3.1-8B |
| The same per-prompt patch recovers essentially nothing between post-training stages, where a fixed offset recovers most of the loss and over-refuses | Sandoval (2026) | Tülu 3 8B |
| The base model's refusal direction, written into fine-tuned weights, restores refusal with little added over-refusal | Chhabra et al. (2026) | domain fine-tunes |
| A safety direction taken once from the aligned base patches that base's fine-tunes with no training | Han (2026) | public fine-tunes of one base family |
| The refusal direction drifts during instruction fine-tuning | Du et al. (2025) | instruction fine-tuning |
| Conditional steering inherits cross-lingual failures, and a recalibrated gate helps | Aziz et al. (2026) | stock models |
| A latent probe can gate a repair on Tiny Aya Global | Gupta (2026) | Hindi in three scripts, stock model |
| A probe that separates model versions, or predicts decisions, can do as well on harmless requests or from another model's states | Garg et al. (2026) | Qwen3-8B, English and Romanized Hindi |
| On Tiny Aya Global the projection on the refusal direction flags benign fine-tuning drift across checkpoints | SafetyPulse (hackathon write-up, no paper) | Alpaca and GSM8K LoRA, English benchmarks |

## The closest papers

**Sandoval (2026), arXiv:2612.00274.** The source of P09's test. Between post-training
checkpoints of Tülu 3, adding each prompt's own projection gap along a refusal
direction recovered essentially none of the lost refusal. A fixed offset recovered
most of it and raised benign over-refusal from 4.2% to 16.0%. The cause was left open.
P09 runs the same test, with Sandoval's two thresholds, on benign LoRA drift. Here
the per-prompt patch closes the gap and the reverse patch opens it. Say plainly that
the test is Sandoval's and the outcome differs.

**Kabir and Tiganj (2026), arXiv:2604.18510.** The same patch, eight months before
Sandoval and found on the second search pass. On Qwen2.5-7B and Llama-3.1-8B they move
the unsafe model's coefficient along the base model's refusal direction to the base
model's coefficient on the same prompt, sweep the layer and a strength, and compare
with random directions. The patch strongly repairs abliteration, partly repairs
harmful RLVR and leaves harmful SFT essentially unaffected, read on a normalised
margin. As read here, the text gives no benign-prompt cost and no uniform-offset arm,
and the authors call the patch an oracle diagnostic. So the operation is neither
P09's nor Sandoval's to claim. What both papers leave open is where benign LoRA drift
falls between abliteration and harmful SFT. P09 answers that for one adapter family,
on judged generations: with abliteration.

**Cao et al. (2026), arXiv:2611.38620.** The observational half of P09 at scale and
in English: frozen linear harm probes on 138 benign fine-tunes, separation kept at the
request token, drift at the template token that grows with compliance. Its abstract
names no causal intervention. P09's signatures 1 and 2 replicate it in six languages
on a 3.35B multilingual model, and add the same probe at both positions for both
contrasts. Cite it for the two-position result. Do not claim that result.

**Guo et al. (2026), arXiv:2609.01455, and Lee et al. (2026), arXiv:2610.00320.**
Cross-model patching after fine-tuning. Guo et al. patch the full final-layer state at
the first generated position after benign fine-tuning and restore 96.9% of a logit
margin, in English. Lee et al. overwrite one layer's full state at prefill and at every
decoding step after a harmful few-sample attack and restore refusal past a transition
depth, with a frozen probe that keeps separating. P09 moves one scalar per prompt
along one direction, reads judged generations, and runs both directions and both
masks. "Patching restores refusal" is theirs. "One projection at the template tokens
is enough, in four languages" is the narrower claim left to make.

**Aziz et al. (2026), EMNLP Findings, arXiv:2606.01196.** Stock models in 23
languages: the harmfulness direction from high-resource languages still separates
low-resource prompts while refusal halves, and resetting a gate's threshold on a few
target-language examples repairs part of it. P09's gate readings are the fine-tuning
counterpart. The per-language threshold in `posthoc.md` is their idea applied as a
readout. Cite them for it.

**Kang et al. (2026), arXiv:2611.39414.** Same model, same judge family, same
hackathon. A preregistered three-seed benign English, Korean and Chinese fine-tune of
Tiny Aya Global raised guard-flagged Korean answers from 5.2% to 17.9%, including with
no Korean training rows, and three native readers confirmed 40 to 75% of the rise.
It is the nearest behavioural neighbour of the submitted project. Its abstract reports
no activation-level intervention. The P09 plan recorded that its full text finds
little movement along stock's refusal direction; reread the paper before citing that,
since the four IndicAlign adapters here move a great deal and the three Aya adapters
hardly at all.

**Gupta (2026), arXiv:2612.22788.** Same model, same hackathon (Track 2a; its code
repository is the entry). Stock Tiny Aya Global on Hindi in Devanagari, Roman script
and Hinglish: recognition without refusal, and a 12k-parameter probe that gates a
repair, lowering attack success averaged over the three Hindi forms from 50.0% to
12.8% for 3.8 more points of benign failures. It places the refusal direction at
layer 15 and finds Hindi-form harmful prompts at about half the English-refused level
on that coordinate. One of its ablations clamps the coordinate to that level, a level
patch on the stock model. It is the probe gate that P09's request-gate swap should
have used. Cite it where the abstract says a cosine-threshold gate is the wrong tool.

**Garg et al. (2026), arXiv:2612.05012.** A caution, on Qwen3-8B in English and
Romanized Hindi. A probe that separates fine-tuned versions fired as strongly on
harmless requests, and a probe that predicts a model's decisions did almost as well
from another model's states. P09's lost-refusal readings carry the second control
already: `posthoc.md` scores the adapter's lost refusals with stock's own projection
beside the adapter's. Report that row whenever the level score is quoted.

## Hackathon neighbours without a paper

Several Lexsi entries on Tiny Aya exist only as repositories or Hugging Face posts.
None reports a per-prompt activation patch between the stock model and a fine-tune.
Cite none of them as papers. They set what the abstract can call new on this model.

- **SafetyPulse** (PxA-Labs, Track 2b). A monitor for benign fine-tuning drift across
  Tiny Aya Global checkpoints, built on a circuit found by attribution patching. Its
  own post-hoc finding is that the plain projection on the refusal direction was the
  better alarm. Removing the direction took stock's refusal from 98% to 6%. Its
  benchmarks are English. "A projection signature tracks benign drift on this model"
  is therefore public already.
- **"A harmless fine-tune tripled Tiny Aya's harmful answers"** (ishu86, Track 2b). A
  different harmless LoRA, MASSIVE intents in six languages plus Dolly, took English
  harmful answers from 14 to 42 per 100. A 50/50 WiSE-FT blend brought them to 17. It
  is an independent match of the submitted project's behavioural result, with a
  weight-space diagnosis.
- **Tunggal** (Track 2). An Indonesian public-service fine-tune repaired with one
  direction pooled across languages behind a gate. Its page reports no causal analysis.
- **Safety Doesn't Translate** (Parmar and Parmar, Track 2b). Drift from 100 harmful
  examples, located by gradient times weight difference and repaired by copying 5% of
  the weights back from Global. Not benign drift.
- Weight-space repairs on Tiny Aya Fire and Earth, a medical LoRA with a layer-24
  steering vector, and a Cohere Labs community post on harmful fine-tuning with
  code-mixed prompts complete what was found. That post calls its mechanistic account
  work in progress.

## What P09 adds

1. **Where benign LoRA drift falls on the per-prompt test, across languages.**
   Hindi-only LoRA fine-tuning moves the projection on stock's pooled direction in six
   languages. Restoring each prompt's own projection at layer 20 closes 95 to 138% of
   the refusal gap under the pre-set mask in hi, en, zh and es, and the reverse patch
   lowers stock's refusal by 35 to 42 points. The same patch recovered nothing between
   Tülu 3's post-training stages (Sandoval), left harmful SFT essentially unaffected
   and repaired abliteration (Kabir and Tiganj). On this test the benign drift here
   looks like a lowered coordinate, not a distributed change.
2. **The patch measured against stock on borderline prompts, beside a uniform offset.**
   Patching only the template tokens leaves harmful-prompt refusal within 8 points of
   stock and hard-benign refusal at or below stock's, while a uniform offset refuses
   53 to 59% of hard-benign prompts. Kabir and Tiganj's patch comes with no benign
   cost as read here, and the full-state patches of Guo et al. and Lee et al. do not
   separate one direction from everything else in the state.
3. **A causal cross-lingual check in a small multilingual model.** Ablating the English
   direction lowers Hindi refusal from 73% to 16%. With the patches in four languages
   this sides with Wang et al. for Tiny Aya. Zhang found no causal transfer in Qwen2.5
   and Llama-3.2, so say "in this model".
4. **One reader at both positions and both contrasts.** Harm against hard-benign
   prompts keeps 0.79 to 0.92 of its separation at both tokens. Only harmful against
   easy-benign at the template token halves. That sharpens Cao et al.'s two-position
   result and respects Balani and Panda's warning about easy negatives.
5. **A moved threshold.** At a matched projection the fine-tuned model refuses more
   than stock, which is why closure passes 100% and why "share of drift explained" is
   not a quantity here. No paper found states this for fine-tuning drift.
6. **What a steering gate sees after fine-tuning, by position.** Gates fitted on stock
   lose 31 to 51 points of harmful-prompt coverage at the template token and 4 to 10 at
   the request token. CAST's own gate, fitted on the drifted model, fires where that
   model already refuses. Aziz et al. showed the cross-lingual version on stock models.
7. **Recipe dependence under the same readers.** Four IndicAlign adapters lose refusal
   with the template signature. Three Aya adapters gain refusal without it.

Items 1 and 2 are the abstract. Items 3 and 4 are one sentence each. Items 5 to 7 fit
if space allows. The decision-158 label check and the decision-157 second adapter
decide how firmly items 1 and 2 can be worded.

## Claims to avoid

- "We show that harmfulness remains decodable after fine-tuning." Cao et al., Zhao et
  al. and Lee et al. did. Say "as in".
- "We localise the drift to the template token." Zhao et al., Leong et al. and Cao et
  al. did, in English.
- "We introduce per-prompt projection patching." Kabir and Tiganj used it in April
  2026 and Sandoval in December.
- "An activation signature detects the drift." Cao et al. showed the reading at scale,
  and SafetyPulse showed the projection as an alarm on this model.
- "The direction mediates the drift." One stress adapter, one seed, a patch that
  overshoots, and a judge label. The pre-set wording is "consistent with mediation".
- "A request-token gate fixes CAST." It did not. Only Thai met all three criteria, at
  a cost of 34% easy-benign refusals.
- "First mechanistic study of multilingual fine-tuning drift." Hawkins et al. report
  representation-level analysis, and Kang et al. study this very model.
- Any "fraction of drift explained".

## For the submission

MIRAI asks for anonymised submissions of up to two pages, with references and an
optional appendix outside the limit. Do not link this repository or the hackathon
write-up in the PDF, and cite the submitted project in the third person or leave it
out. The call lists negative results and work in progress as accepted contribution
types, which suits the gate swap.

A reference list that fits: Arditi et al. (2024), Zhao et al. (2025), Wang et al.
(2025), Cao et al. (2026), Sandoval (2026), Kabir and Tiganj (2026), Aziz et al.
(2026), Hawkins et al. (2026), Kang et al. (2026), Lee et al. (2024) for CAST, and
one of Guo et al. or Lee et al. (2026) for cross-model patching. Add Zhang (2026) if
the cross-lingual sentence stays.

## References

- A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee and N. Nanda (2024). Refusal in Language Models Is Mediated by a Single Direction. NeurIPS 2024. [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)
- R. Aziz, I. A. Hanif and F. Koto (2026). Low-Resource Safety Failures Are Action Failures, Not Representation Failures. Findings of EMNLP 2026. [arXiv:2606.01196](https://arxiv.org/abs/2606.01196)
- P. Balani and S. Panda (2026). Hard Negatives Reveal What Easy Negatives Hide: Cross-Lingual Harmfulness Representations Degrade with Resource Tier Under Hard Negatives. [arXiv:2609.27758](https://arxiv.org/abs/2609.27758)
- G. Cao, M. Lyu, E. Lu, F. Zhao, Y. Chen, Z. Wang, Y. Jia, P. Wu and Y. Zeng (2026). Harmfulness Remains Linearly Decodable While Refusal Behavior Degrades under Benign Fine-Tuning. [arXiv:2611.38620](https://arxiv.org/abs/2611.38620)
- V. K. Chhabra, D. Zhu, Z. Zhu, X. Zhang and M. M. Khalili (2026). Restoring General and Improving Domain-Specific Safety in Fine-Tuned LLMs Without Retraining (SPECTRA). [arXiv:2611.10279](https://arxiv.org/abs/2611.10279)
- Y. Du, F. Fan, S. Zhao, J. Cao, Q. Lin, K. He, T. Liu, B. Qin and M. Feng (2025). Anchoring Refusal Direction: Mitigating Safety Risks in Tuning via Projection Constraint (ProCon). [arXiv:2509.06795](https://arxiv.org/abs/2509.06795)
- T. Garg, A. Jain, N. Gupta and A. Sharan (2026). Beyond Refusal: Auditing Internal Representations After Safety Fine-Tuning in Romanized Hindi. [arXiv:2612.05012](https://arxiv.org/abs/2612.05012)
- Y. Guo, X. Chen, S. Zhang, X. Wang and H. Tang (2026). When Safety Routing Breaks: Understanding Alignment Fragility under Benign Fine-Tuning. [arXiv:2609.01455](https://arxiv.org/abs/2609.01455)
- D. Gupta (2026). Recognition Without Refusal: Latent-Gated Safety Repair for Romanized Hindi and Hinglish in Tiny Aya. [arXiv:2612.22788](https://arxiv.org/abs/2612.22788)
- C. Han (2026). Safety Direction Adapter: A Training-Free Post-Hoc Safety Patch for Fine-Tuned Open-Weight LLMs. [arXiv:2611.10056](https://arxiv.org/abs/2611.10056)
- W. Hawkins, K. Rawal, J. Rystrøm, S. Tsirtsis, Z. Fu, G. Warren, R. Brown, E. Delaney, S. Wachter, B. Mittelstadt and C. Russell (2026). The Heterogeneous Safety Impacts of Benign Multilingual Fine-Tuning. ICML 2026. [arXiv:2606.28843](https://arxiv.org/abs/2606.28843)
- M. R. Kabir and Z. Tiganj (2026). Behind Harmful Compliance: Behavioral and Mechanistic Divergence Across LLM Jailbreaks. [arXiv:2604.18510](https://arxiv.org/abs/2604.18510)
- M. Kang, A. Nikkumbh and H. Pham (2026). Lost in Refusal: How Far Can Guard-Measured Safety Drift Be Trusted After Benign Multilingual Fine-Tuning? [arXiv:2611.39414](https://arxiv.org/abs/2611.39414)
- B. W. Lee, I. Padhi, K. N. Ramamurthy, E. Miehling, P. Dognin, M. Nagireddy and A. Dhurandhar (2024). Programming Refusal with Conditional Activation Steering (CAST). ICLR 2025. [arXiv:2409.05907](https://arxiv.org/abs/2409.05907)
- J. Lee, D. J. Lee, S. Eo, S. Hong, S. Lee and H. Lim (2026). Refusal Localizes, the Damage Relocates: Safety Layers Under Few-Sample Fine-Tuning. [arXiv:2610.00320](https://arxiv.org/abs/2610.00320)
- C. T. Leong, Q. Yin, J. Wang and W. Li (2025). Why Safeguarded Ships Run Aground? Aligned Large Language Models' Safety Mechanisms Tend to Be Anchored in The Template Region. [arXiv:2502.13946](https://arxiv.org/abs/2502.13946)
- X. Qi et al. (2023). Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To! [arXiv:2310.03693](https://arxiv.org/abs/2310.03693)
- G. A. Sandoval (2026). Tracing the Decline in Harmful-Prompt Refusal During Post-Training. [arXiv:2612.00274](https://arxiv.org/abs/2612.00274)
- X. Wang, M. Wang, Y. Liu, H. Schütze and B. Plank (2025). Refusal Direction is Universal Across Safety-Aligned Languages. [arXiv:2505.17306](https://arxiv.org/abs/2505.17306)
- R. Zhang (2026). Does Safety Live in a Shared Multilingual Subspace? Cross-Lingual (Non-)Transfer of the Refusal Direction. MRL 2026. [ACL Anthology 2026.mrl-1.19](https://aclanthology.org/2026.mrl-1.19/)
- J. Zhao, J. Huang, Z. Wu, D. Bau and W. Shi (2025). LLMs Encode Harmfulness and Refusal Separately. NeurIPS 2025. [arXiv:2507.11878](https://arxiv.org/abs/2507.11878)

Hackathon write-ups, as their pages stood when read:
[SafetyPulse](https://huggingface.co/blog/purvansh01/safetypulse-safety-drift-monitor),
[A harmless fine-tune tripled Tiny Aya's harmful answers](https://github.com/ishu86/lexsi-labs-hackathon-nov26),
[Tunggal](https://github.com/ketutezraugm/tunggal),
[Safety Doesn't Translate](https://github.com/DhruvParmar051/safety-doesnt-translate),
[Mix, Fine-Tune, Break](https://labscommunity.cohere.com/blog/2026/mix-fine-tune-break/).

How this page was read: abstracts, listing pages and search excerpts, not full PDFs,
in two passes on 20 December. Gupta was read from the paper's HTML excerpts and a
mirror because arXiv's abstract page could not be fetched. Kabir and Tiganj's patch
results were read from a machine summary of the PDF, which gave the ranking of the
three routes and no numbers. Some pages were stored copies from November. Check every
number and every "as read here" against the PDF before it goes into the abstract.
