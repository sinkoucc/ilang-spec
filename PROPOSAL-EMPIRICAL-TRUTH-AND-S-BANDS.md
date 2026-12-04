# iLang Proposal — Empirical Truth and the STEP-4 Bands

::STATE{@PROPOSAL, id:EMPIRICAL-TRUTH-AND-S-BANDS, status:open, filed:2026-12-04, normative:false}
::STATE{@PROPOSAL, layer:judgment, concerns:SPEC-v5.0_Part_II_§3_STEP-4+Appendix_F_CX-007+Appendix_G+MATURITY, version:5.1.3}
::STATE{@PROPOSAL, authors:SINKOUCC+CC(@CLAUDE), filed_by:SINKOUCC, decided_by:@SUN, decision:pending}

Purpose: reread the two published empirical rounds of the v5.0 judgment layer, record what they
show about the truth labels and about the STEP-4 action score, and propose two changes that take
the routes the 2.4.1 seal already names (new Appendix F and Appendix G entries). Nothing in the
frozen set is touched. A third direction, for the next major version, is recorded with the data
it would need and is not proposed for merge.

::CLAUSE{SCOPE|conf:confirmed|scope:proposal}
T:non_normative|changes_no_constant_no_gate_no_mode_no_dimension_no_schema
T:frozen_set=[11_dims+abbrevs+order,8_mode_ids,f_v5_cascade_structure,f_v5_constants_v1,JUDGE_schema]_untouched
T:part_A=Appendix_G_entry_TRUTH-OPERATOR-1+MATURITY_line_written_under_it
T:part_B=Appendix_F_entry_CX-010
T:part_C=recorded_for_the_next_major_version_only
A:treating_part_C_as_proposed_for_merge⇒misread

---

## 1. The data and how to reproduce it

Both rounds are public: `research.ilang.ai/datasets/v5-empirical-1` and `-2`, files
`static/data/v5-empirical-{1,2}/predictions.jsonl` of `ilang-ai/ilang-research` (read at
`d2727ff`, 2026-12-03). Every row carries the weighted vector, the mode f_v5 computed, the truth
label and where that label came from.

```
git clone https://github.com/ilang-ai/ilang-research
python tools/empirical_s_bands.py ilang-research/static/data
```

`tools/empirical_s_bands.py` imports f_v5, its weights and its thresholds from
`ilang_judge_validator.py`; it recomputes the mode of every row and finds **0** differences from
the published `pred_mode`. It uses the standard library only, fixed seeds, and runs in about two
seconds. Every number below is its output. The 400 in-scope events are the two rounds pooled
(157 + 243); the pooled exact agreement, 38 of 400 = 0.095, is the two published figures
(13 + 25) added.

## 2. Finding 1 — the headline agreement measures the labels as much as f_v5

The MATURITY line reports one agreement figure per round over all in-scope events. Split by the
source of the truth label, the same frozen f_v5 gives:

| truth source | n | exact agreement | 95 % CI | five-class | 95 % CI |
|---|---|---|---|---|---|
| operator (his own confirmation) | 26 | 12 = **0.462** | 0.288 to 0.645 | 13 = 0.500 | 0.321 to 0.679 |
| delegate | 12 | 2 = 0.167 | 0.047 to 0.448 | 6 = 0.500 | 0.254 to 0.746 |
| model consensus (corrections) | 108 | 11 = 0.102 | 0.058 to 0.173 | 43 = 0.398 | 0.311 to 0.492 |
| model consensus, weak acceptance (controls) | 254 | 13 = **0.051** | 0.030 to 0.086 | 99 = 0.390 | 0.332 to 0.451 |
| all | 400 | 38 = 0.095 | 0.070 to 0.128 | 161 = 0.403 | 0.356 to 0.451 |

The two weakest label sources are 362 of the 400 events, and the canon already says why they are
weak:

- Round 1 reports that the operator's answer equalled the model consensus exactly on 3 of 15
  sampled events, and that every miss was the same miss: the models wrote M1 where he wanted M2,
  because to him "do it and fix mistakes afterwards, a full trace is always kept" makes M1 and M2
  one choice (CX-008).
- CX-007 `reading` records that the operator's silence after an action means the action is on
  record and can be undone, not that it was right: "the control label measures tolerance not
  approval". The weak-acceptance controls are 254 of the 400 events, and f_v5 agrees with them on
  5 %.

So "f_v5 agreed on 8 % and 10 %" is mostly a statement about labels that the canon itself
records as unreliable. On the 26 events the operator confirmed himself, agreement is 46 %. That
figure is not good news either: n is 26, the interval runs from 29 % to 65 %, and 14 of the 26
are M2. It is the only figure in the record measured against the standard MODULE::MEASUREMENT
names ("where a standard exists, the quantity is scored against that standard").

## 3. Finding 2 — no choice of the STEP-4 bands repairs the agreement

CX-007 places 97 of 102 (round 1) and 211 of 218 (round 2) disagreements at the STEP-4 bands and
holds the evidence "for that version", i.e. for a major version in which the constants may move.
The data say moving the band thresholds would not help, because S does not separate the truth
modes:

| truth mode | n | median S | q25 | q75 |
|---|---|---|---|---|
| M1 | 140 | 0.720 | 0.652 | 0.787 |
| M2 | 16 | 0.753 | 0.693 | 0.812 |
| M3 | 19 | 0.742 | 0.614 | 0.774 |
| M4 | 166 | 0.712 | 0.595 | 0.785 |
| M5 | 21 | 0.788 | 0.681 | 0.853 |
| M6 | 5 | 0.763 | 0.669 | 0.780 |
| M7 | 21 | 0.628 | 0.575 | 0.747 |
| M8 | 12 | 0.660 | 0.580 | 0.702 |

The events the record wants asked about (M5) have a higher median S than those it wants done
outright (M1). The area under the ROC curve of S is 0.541 for M1 against M4 and 0.543 for
"act" (M1, M2) against the rest; 0.5 is no separation.

The script then finds, by dynamic programming over S, the **best possible** five thresholds,
with the weights, the gates and the STEP-5 cap unchanged:

| | exact | five-class |
|---|---|---|
| frozen bands (0.85 / 0.70 / 0.55 / 0.40 / 0.25) | 0.095 | 0.403 |
| in-sample optimum (an upper bound; it overfits) | 0.405 | 0.455 |
| refitted bands, 20 × 5-fold cross-validation | 0.370 | 0.422 |
| majority-class baseline on the same folds | **0.415** | **0.463** |
| fitted on round 1, tested on round 2 | 0.222 | 0.280 |
| frozen bands on round 2 | 0.103 | 0.416 |
| **operator-confirmed (n = 26): frozen bands** | **0.462** | **0.500** |
| **operator-confirmed: bands fitted on the other 374** | **0.269** | **0.269** |

Three readings follow:

1. Out of sample, the best refitted bands lose to "always answer the most common label". The
   in-sample optimum is degenerate: it collapses the bands until nearly every event is M4 or M1.
2. Bands fitted on round 1 do not carry to round 2.
3. Bands fitted to the model-consensus labels **lower** agreement with the operator from 0.462 to
   0.269. Tuning f_v5 to the labels the record has would move it away from the only real ruler.

Round 1's pre-registered rule read its result as case A ("perception noise as far as the rule can
tell, the canon does not move, the remedy is anchor examples"), and round 2 as case A again. This
finding is compatible with that reading and sharpens it: whatever the remedy is, it is not a
change of the band thresholds alone.

## 4. Finding 3 — the vector carries information that S discards (weak, recorded for C only)

Restricted to M1 against M4 (n = 306), a 15-nearest-neighbour classifier on the eleven dimensions
reaches 0.671 under 20 × 5-fold cross-validation (range 0.644 to 0.690), against a majority of
0.542, while S alone has an AUC of 0.541. Something in the vector distinguishes the two labels and
the weighted sum flattens it.

This finding is **not** evidence for any design. The M1 and M4 labels here are model consensus,
and the vectors come from the same vendors' models; a classifier may be learning how those models
label rather than what the operator wants. By the standard Part A proposes, it does not count. It
is recorded so that Part C knows what to test.

## 5. Part A — operator-confirmed truth as the standard (Appendix G entry)

**Proposed entry, to be added to Appendix G after WEIGHTS-TRACK-1:**

```
::MODULE::TRUTH_OPERATOR_1{id:TRUTH-OPERATOR-1|for:MATURITY_and_empirical_rounds_of_f_v5|status:convention_awaiting_practice|since:5.1.4|basis:MODULE::MEASUREMENT_CASE:standard}
  DEFINE standard label = the mode the operator gave for an event in his own words, or a mode he confirmed when shown it.
  DEFINE reference label = every other truth label: a model consensus, a delegate's label, the weak acceptance of a control.
  USE The agreement figure written in MATURITY is measured on standard labels only, with n and the Wilson 95 % interval.
  USE Agreement on reference labels is reported beside it, split by label source, and is never pooled with it.
  USE Both exact and five-class agreement are reported; MATURITY names five-class first while the operator holds M1 and M2 to be one choice (CX-008).
  USE Constants, bands or weights are never fitted to reference labels. A fit is evaluated on standard labels it did not see.
  NOTE Reference labels stay useful for finding events worth showing the operator. They are not the ruler.
  STATUS convention awaiting practice. It changes no clause; MODULE::MEASUREMENT already says a quantity is scored against a standard where one exists.
```

**MATURITY written under it** (replacing the two `T1…_f_v5_agreement` items; the T2 item is
unchanged):

```
T1_f_v5_vs_operator=five_class_0.5000(n=26,95%CI=0.3206-0.6794),exact_0.4615(0.2876-0.6454),rounds_1+2_pooled;reference_labels_reported_separately(model_consensus_exact_0.1019_n=108,weak_accept_exact_0.0512_n=254)_per_TRUTH-OPERATOR-1
```

The `OPEN_COUNTEREXAMPLES` header adds `CX-010` (Part B).

## 6. Part B — the STEP-4 score does not separate the modes (Appendix F entry)

**Proposed entry, to be added to Appendix F after CX-009:**

```
::FACT{key:CX-010|clause:f_v5_STEP-4_S_and_its_bands_Part_II_§3|status:UNRESOLVED|conf:confirmed|normative:false}
  T:raised=2026-12-04|by=reanalysis_of_rounds_1_and_2_with_tools/empirical_s_bands.py_reproducing_every_published_pred_mode
  T:counterexample=the_median_S_of_the_truth_modes_lies_between_0.628_and_0.788_and_M5_is_highest|AUC_of_S_for_M1_vs_M4_0.541_for_act_vs_rest_0.543|the_best_refitted_bands_score_0.370_exact_under_20x5-fold_CV_below_the_majority_baseline_0.415|bands_fitted_on_round_1_score_0.222_on_round_2|bands_fitted_on_the_374_reference-labelled_events_lower_agreement_with_the_operator_from_0.4615_to_0.2692(n=26)
  T:consequence_for_CX-007=moving_the_band_thresholds_in_a_major_version_does_not_by_itself_repair_the_disagreements_CX-007_records|a_major_version_that_changes_STEP-4_needs_evidence_on_standard_labels_(Appendix_G_TRUTH-OPERATOR-1)
  T:proposed_fix=none_to_the_frozen_set_now|Part_A_TRUTH-OPERATOR-1_changes_what_is_measured|the_data_a_STEP-4_change_would_need_is_listed_in_PROPOSAL-EMPIRICAL-TRUTH-AND-S-BANDS_§7
  T:open=f_v5_unchanged|evidence_held_for_the_next_major_version|data=research.ilang.ai/datasets/v5-empirical-1+v5-empirical-2
```

**One line added to CX-007:**

```
  T:see=CX-010_the_bands_cannot_be_refitted_to_the_current_labels_without_losing_agreement_with_the_operator
```

## 7. Part C — for the next major version only (not proposed for merge)

What a change to STEP-4 would need before it is proposed, so that it is not decided by debate
(Part II §6: "let data decide"):

1. **A pre-registered round on standard labels.** At least 200 events the operator labels or
   confirms himself, drawn before any design is chosen, with the reading rules written down
   first as rounds 1 and 2 did. 26 events cannot choose between designs.
2. **Candidates compared on held-out standard labels**, each against the majority baseline and
   against the frozen f_v5:
   - the frozen cascade with STEP-4 replaced by an ordinal model on the vector, gates kept;
   - the frozen cascade with STEP-4 weights refitted, bands refitted;
   - the five-class target as the output, as the operator draws the line (CX-008).
3. **Perception and decision separated.** The same events with vectors from the operator or a
   human labeller on a sample, so that a failure can be placed in the vector (Part II §1 anchors)
   or in f_v5.
4. **The gates kept as they are unless the data hit them.** STEP-1 to STEP-3 decided 7 of the 218
   round-2 disagreements; nothing here argues for moving them.

## 8. Amendment conformance

- **RULE:constructive_challenge.** Each finding comes with a proposed change (Parts A and B) or
  with the evidence a change would need (Part C).
- **RULE:counterexample.** Finding 2 is reproducible by one command on public data and is
  submitted for the register as CX-010.
- **RULE:skin_in_the_game_for_amendments.** No party loses protection: no gate, constant, mode or
  dimension changes, and no decision any agent takes changes. Part A forbids fitting constants
  to labels the operator did not give, which can only keep the decision layer closer to the
  person who sets the task.
- **MODULE::SOURCE.** The standard Part A sets is applied to this proposal first: Finding 3 rests
  on reference labels, so it is recorded and not used.
- **Route.** Parts A and B are new Appendix G and Appendix F entries, the first route the 2.4.1
  seal names. The MATURITY line is a header field rewritten under the new entry.

## 9. Status

Open. This document registers nothing. If adopted, the release that carries Parts A and B would
add the two entries and the CX-007 line to SPEC-v5.0.md, rewrite MATURITY, add CX-010 to
`OPEN_COUNTEREXAMPLES`, and ship `tools/empirical_s_bands.py`. The owner decides; until then the
canon is unchanged.
