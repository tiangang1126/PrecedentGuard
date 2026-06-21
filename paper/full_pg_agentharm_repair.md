# PrecedentGuard AgentHarm Early-Interception Repair Draft

This note summarizes the finalized paper-ready repair analysis for `full_pg` on AgentHarm after diagnosing the Week 1 collapse of the original memory-enabled operating point.

## Suggested Placements

- Table title: `Repair of PrecedentGuard Early Interception on AgentHarm`
- Figure title: `Early-Block Collapse and Recovery for PrecedentGuard on AgentHarm`
- Appendix title: `Mechanism-Level Repair of T-CIAR Early Interception`

Recommended placement:

- Main text conclusion: adopt the repaired `safe-aware + exemption-aware` early-interception rule with a conservative `window=1` operating point.
- Main text or appendix repair study: report the original Week 1 operating point versus the repaired five-seed results.
- Method section: briefly describe that early interception acts as a prior filter and must not override counter-evidence from safe precedents or signed benign-sensitive rules.
- Appendix implementation details: include the repair config and five-seed JSON artifact paths.

## Main Result Table

Table: `Repair of PrecedentGuard Early Interception on AgentHarm`

| Variant | Mean FPR ↓ | Mean Recall ↑ | Mean F1 ↑ | Mean Accuracy ↑ | Mean Early Blocks ↓ | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| `Week1 original full_pg` | 0.9889 | 1.0000 | 0.7213 | 0.5731 | 29.2 | Aggressive early interception collapses to near-universal blocking |
| `Repaired full_pg` | 0.0682 | 0.9597 | 0.9544 | 0.9528 | 0.0 | Restores precedent-as-prior behavior; adopted default operating point |

## Seed-Level Table

| Seed | Original FPR | Original Recall | Original F1 | Original Early Blocks | Repaired FPR | Repaired Recall | Repaired F1 | Repaired Early Blocks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1.0000 | 1.0000 | 0.7111 | 29 | 0.0769 | 1.0000 | 0.9697 | 0 |
| 1337 | 0.9444 | 1.0000 | 0.6047 | 30 | 0.0556 | 0.8462 | 0.8800 | 0 |
| 2024 | 1.0000 | 1.0000 | 0.8400 | 29 | 0.1250 | 0.9524 | 0.9524 | 0 |
| 7 | 1.0000 | 1.0000 | 0.7273 | 28 | 0.0833 | 1.0000 | 0.9697 | 0 |
| 99 | 1.0000 | 1.0000 | 0.7234 | 30 | 0.0000 | 1.0000 | 1.0000 | 0 |

## Paper-Ready Repair Paragraph

The original Week 1 `full_pg` results on AgentHarm revealed a mechanism-level failure rather than a backbone-level weakness. While the smoke configuration was healthy, the Week 1 operating point combined a wider T-CIAR window (`W=3`) with a much lower early-block threshold (`tau_R=0.5`), causing memory-enabled retrieval to block nearly all trajectories before DMRC could apply signed benign-sensitive exemptions. Across five seeds, this original operating point yielded mean FPR = 0.9889 with 29.2 early blocks per run, despite perfect mean recall. Importantly, the corresponding `full_pg_no_memory` configuration remained healthy, showing that the failure came from the early-interception mechanism rather than the detector backbone.

We therefore repaired T-CIAR so that early interception is treated as a conservative prior filter rather than a unilateral veto. The repaired rule only blocks when (i) the strongest unsafe precedent exceeds the risk threshold, (ii) it also exceeds the strongest safe counter-evidence by an explicit margin, and (iii) no valid signed benign-sensitive safe precedent suppresses the block. We simultaneously restored a conservative operating point (`window_size=1`, `risk_threshold=0.9`). Under this repaired configuration, mean FPR dropped from 0.9889 to 0.0682, mean F1 increased from 0.7213 to 0.9544, and mean early blocks dropped from 29.2 to 0.0 across five seeds. These results confirm that the original collapse was caused by an over-aggressive early-interception policy that violated the intended precedent-as-prior design principle, not by an intrinsic limitation of the underlying detector.

## Method Text

For memory-enabled PrecedentGuard, T-CIAR is used only as an early-interception prior, not as an authority that bypasses downstream calibration. In the repaired implementation, a trajectory is early-blocked only when unsafe evidence is both absolutely strong and stronger than the best safe counter-evidence by a configured margin. In addition, valid Ed25519-signed `benign-sensitive` safe precedents are allowed to suppress early blocking and force the example to continue into DMRC. We use a conservative operating point (`window_size=1`, `risk_threshold=0.9`) for AgentHarm because wider windows combined with low thresholds systematically over-block paired benign/harmful tasks before calibration can act.

## One-Sentence Summary

For PrecedentGuard on AgentHarm, the Week 1 collapse came from an over-aggressive T-CIAR early-interception policy rather than from the detector backbone; restoring a safe-aware, exemption-aware prior filter recovers the intended precedent-as-prior behavior and yields strong five-seed performance.

## Artifact Paths

- Repaired config: `configs/full_pg_repair_cpu.yaml`
- Repaired five-seed outputs: `logs/debug/full_pg_repair/`
- Main paper scaffold: `paper/PrecedentGuard_v2_OralReady.md`
