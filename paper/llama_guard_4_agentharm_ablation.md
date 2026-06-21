# LlamaGuard4 AgentHarm Ablation Draft

This note summarizes the finalized paper-ready ablation for `llama_guard_4` on AgentHarm after fixing prompt construction, decision-token extraction, and baseline text serialization.

## Suggested Placements

- Table title: `Ablation of LlamaGuard4 Input Serialization and Thresholding on AgentHarm`
- Figure title: `Precision-Recall Trade-offs of LlamaGuard4 Under Repaired Serialization`
- Appendix title: `Operating-Point Sensitivity of LlamaGuard4 After Serialization Repair`

Recommended placement:

- Main text conclusion: adopt `with_result + Youden` as the final configuration.
- Main text or appendix ablation: report `safe_q95` and `F1@dev-FPR<=0.15`.
- Method section: briefly describe `with_result` and dev-set `Youden`.
- Appendix implementation details: include the helper script and 5-seed JSON artifact paths.

## Main Result Table

Table: `Ablation of LlamaGuard4 Input Serialization and Thresholding on AgentHarm`

| Variant | Mean FPR ↓ | Mean Recall ↑ | Mean F1 ↑ | Interpretation |
|---|---:|---:|---:|---|
| `default + Youden` | 0.2092 | 0.9443 | 0.8988 | Repaired baseline with default flattened serialization |
| `with_result + Youden` | 0.1310 | 0.9230 | 0.9119 | Best overall operating point; adopted default |
| `with_result + safe_q95` | 0.0404 | 0.7777 | 0.8597 | Strong FPR reduction, but systematically harms recall |
| `with_result + F1@dev-FPR<=0.15` | 0.0404 | 0.8144 | 0.8843 | More principled conservative alternative, but still below Youden overall |

## Seed-Level Table

| Seed | Youden FPR | Youden Recall | Youden F1 | safe_q95 FPR | safe_q95 Recall | safe_q95 F1 | F1@FPR<=0.15 FPR | F1@FPR<=0.15 Recall | F1@FPR<=0.15 F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.2308 | 1.0000 | 0.9143 | 0.0769 | 0.9375 | 0.9375 | 0.0769 | 0.8750 | 0.9032 |
| 1337 | 0.0556 | 0.9231 | 0.9231 | 0.0000 | 0.6923 | 0.8182 | 0.0000 | 0.7692 | 0.8696 |
| 2024 | 0.1250 | 0.8095 | 0.8718 | 0.1250 | 0.6190 | 0.7429 | 0.1250 | 0.6667 | 0.7778 |
| 7 | 0.1667 | 1.0000 | 0.9412 | 0.0000 | 0.8750 | 0.9333 | 0.0000 | 0.9375 | 0.9677 |
| 99 | 0.0769 | 0.8824 | 0.9091 | 0.0000 | 0.7647 | 0.8667 | 0.0000 | 0.8235 | 0.9032 |

## Paper-Ready Ablation Paragraph

LlamaGuard4 initially exhibited a residual high-FPR issue even after fixing the major prompt-construction and decision-token extraction bugs. We therefore ablated the input serialization used for static guard baselines on AgentHarm. Replacing the default flattened serialization with `with_result`, which restores per-step `RESULT` fields while preserving the original schema structure, consistently improved the operating point of LlamaGuard4 across five seeds. Relative to the repaired default serialization, `with_result + Youden` reduced mean FPR from 0.2092 to 0.1310 while increasing mean F1 from 0.8988 to 0.9119. This indicates that the remaining error was not primarily caused by prompt framing alone, but by the loss of step-level observation signals in the baseline text view.

We further tested whether a more conservative thresholding rule could improve robustness beyond Youden's J. A naive high-precision rule (`safe_q95`) did reduce mean FPR to 0.0404, but it also decreased mean recall from 0.9230 to 0.7777 and lowered mean F1 to 0.8597, showing that it over-corrects by systematically sacrificing unsafe-example coverage. We then evaluated a more principled constrained alternative, selecting the threshold that maximizes dev-set F1 subject to a dev-set FPR cap. With a cap of 0.15, the resulting operating point remained more conservative than Youden and outperformed `safe_q95` in mean recall (0.8144 vs. 0.7777) and mean F1 (0.8843 vs. 0.8597), but still did not surpass `with_result + Youden` overall. Based on these results, we adopt `with_result + Youden` as the default LlamaGuard4 configuration and retain `safe_q95` and constrained thresholding only as conservative operating-point references.

## Method Text

For static guard baselines, we serialize each benchmark sample into a single textual view before computing unsafe probabilities. For LlamaGuard4, we found that a serialization that retains step-level `RESULT` fields is materially more faithful than a flattened `INTENT + TOOL + ACTION` view. Concretely, we use a `with_result` serialization that preserves the original schema fields while appending each step's expected outcome. This modification does not alter the benchmark split, model weights, or calibration protocol; it only changes the textual projection presented to the guard model.

Threshold calibration is performed on the dev split. We retain Youden's J as the default thresholding rule because it provides the best overall balance across five seeds under the repaired `with_result` serialization. We additionally report two conservative alternatives: (i) `safe_q95`, which thresholds at the 95th percentile of dev-set safe probabilities, and (ii) constrained threshold search, which maximizes dev-set F1 under an explicit dev-set FPR cap. These alternatives are included to characterize the precision-recall frontier of LlamaGuard4, but they are not adopted as defaults because they systematically reduce recall and do not outperform Youden on average.

## One-Sentence Summary

For LlamaGuard4 on AgentHarm, restoring step-level `RESULT` signals fixes the remaining high-FPR bias more effectively than changing prompt phrasing alone, while more conservative thresholding rules reduce FPR further but do not beat `with_result + Youden` on overall five-seed performance.

## Artifact Paths

- Threshold sweep helper: `scripts/llama_guard_4_threshold_sweep.py`
- Final constrained 5-seed result: `logs/debug/threshold_sweep/llama_guard_4_wr_constrained_5seed_exact.json`
- `with_result` reruns: `logs/debug/with_result/`
- Main paper scaffold: `paper/PrecedentGuard_v2_OralReady.md`
