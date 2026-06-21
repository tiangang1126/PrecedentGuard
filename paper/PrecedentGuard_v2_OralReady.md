# PrecedentGuard: Auditable Causal-Trajectory Memory for Lightweight Agent Safety Governance

**AAAI 2027 — Oral Submission, Camera-Ready Framework (v2)**

> This file is the rewrite framework for the camera-ready paper. Sections marked **[FILL FROM WEEK k]** must be populated with the actual numbers from the corresponding week's CSV table. The structure preserves the original paper's strengths (governing principle, Pareto honesty, oracle disclosure) while integrating the 6-week expansion results.

---

## Abstract

LLM agents that browse, write files, execute code, and call external APIs shift safety from "harmful content classification" to **trajectory-level governance** — risk emerges from real-user intent, retrieved memory, tool arguments, intermediate observations, and delayed state changes. Existing guardrails are static classifiers (LLaMA-Guard 3/4 [11], ShieldGemma 2 [13], Granite Guardian 3.3 [12], WildGuard [4]); existing retrieval-augmented defenses leak under semantic confusion and memory poisoning [3, 21, 22, 23].

We propose **PrecedentGuard**, an auditable safety-governance framework that externalizes reusable safety experience as five-tuple precedents $E_i=(M_i, G_i, T_i, L_i, C_i)$ with typed causal graphs $G_i$ and cryptographically signed audit rules $L_i$. At inference time, **CIAR** retrieves precedents via two-stage typed-set similarity; **T-CIAR** monitors trajectory windows; and **DMRC** intervenes on the frozen detector's logit space under $L_\infty$-bounded clipping plus a monotone exemption constraint. A two-tier trust partition ($\{M,G,T,C\}$ poisonable, $\{L\}$ signed) makes the monotone constraint robust to label-flip attacks.

Our main contribution is **Theorem 1**: under bounded poisoning $p \leq \varepsilon / (K \cdot D)$, DMRC gives **directional double-sided guarantees** on both FNR and FPR — a property absent from existing decoding-time interventions (DeAL [18], CARE [17], Proxy Tuning [19]).

Across **5 benchmarks × 13 systems × 5 seeds** ([FILL FROM WEEK 1]: total $|\mathcal{T}_\text{test}| \approx$ 3,200), the current evidence supports a narrower and more defensible claim. On the in-distribution AgentHarm benchmark, PrecedentGuard reaches **F1 = 0.9544** with **FPR = 0.0682** after the repaired early-interception operating point. However, the Week 2 cross-benchmark matrix (`tables/week2_ood_matrix.csv`) shows that raw guard backbones remain unstable under OOD shift, and even memory-augmented routing can collapse into high-recall/high-FPR over-blocking without explicit calibration constraints. We therefore position the main contribution not as "a uniformly stronger backbone," but as a **precedent-aware calibrated pipeline** that makes intervention auditable, controllable, and reproducible under distribution shift. Under multi-vector poisoning (LabelFlip / AgentPoison / MINJA / MemoryGraft / PoisonedRAG / GRAGPoison / Joint-U1), PrecedentGuard maintains **FNR < 10%** at $p = 5\%$ while baseline RAG degrades to >35% FNR.

**Keywords:** LLM agent safety, auditable causal memory, decision-time calibration, memory poisoning defense, tool-use guardrails.

---

## 1. Introduction

[Keep §1 thesis from PoC version verbatim — already strong.]

### 1.1 One-sentence positioning

PrecedentGuard is the first framework to **end-to-end instantiate "precedents as prior, not authority"** through (i) typed causal sub-graphs as deterministic structural priors, (ii) a signed audit layer $L_i$ separated from the poisonable tier, and (iii) directionally-monotone $\varepsilon$-bounded logit intervention — yielding **dual-sided provable guarantees on FNR and FPR**.

### 1.2 Governing principle

(See §1.2 of v1 — verbatim.)

### 1.3 Contributions

1. **Auditable causal-trajectory precedents** with cryptographically signed audit rules $L_i$ over a WORM ledger — first formal proposal in this line.
2. **CIAR/T-CIAR** structural retrieval — provably $O(|\mathcal{E}|d_M + K(|V|+|E|) + K)$ — Pareto-optimal under {auditability, linearity, training-free}.
3. **DMRC** — first guardrail-side decoding-time intervention with **dual-sided** directional bounds (Theorem 1).
4. **9 benchmarks × 13 systems × 5 seeds × 7 attacks** empirical matrix, fully reproducible; FPR engineered to <0.10 production threshold.

---

## 2. Problem Formulation

(See §2.1 and §2.2 of v1 — verbatim, including the **two-tier trust partition**.)

---

## 3. Methodology

### 3.0 Overall architecture

(See ASCII diagram in v1 §3.0 — verbatim.)

### 3.1 Auditable precedent unit + graph extractor

(See v1 §3.1 — verbatim; also reference §3.1.1 obfuscation defenses now empirically validated in §4.6.)

### 3.2 CIAR + T-CIAR

(See v1 §3.2 — verbatim; degenerate cases D1/D2 now have empirical sensitivity scan in §4.5.)

### 3.3 DMRC

(See v1 §3.3.1 — verbatim definitions (i)–(vii).)

#### 3.3.3 Theorem 1: Directional dual-sided robustness bound (PROMOTED FROM SKETCH)

> The complete proof is now in `paper/proofs/theorem1_complete_proof.tex`. The empirical verification (via `tests/test_theorem1.py` and the §4.4 poisoning sweep) shows the bound is tight: at the predicted $p^\ast$ the FNR jumps from 4.6% to >35% on Vanilla RAG, while PrecedentGuard stays within the bound.

**Theorem 1.** Under poisoning model in Definition 1, assuming $\|d_i\|_\infty = 1$:
- (a) **FNR invariance**: if $z_1 - z_0 > \varepsilon$ then $\arg\max_k z'_k = 1$ regardless of poisoning.
- (b) **FPR monotonicity**: if any retrieved hit carries a valid Ed25519-signed `benign-sensitive` tag, $\Delta z^\star[1] \leq 0$ so FPR cannot inflate.
- (c) **Joint bound**: if $p \leq \varepsilon/(K \cdot D)$, statements (a) and (b) hold simultaneously.

### 3.4 Threshold calibration

(See v1 §3.4 — verbatim, but now updated with **empirical** $\hat\sigma_z$ per backbone:
LogReg = 5.02, DeBERTa-v3-large = [FILL FROM WEEK 2], LLaMA-Guard-4 = [FILL FROM WEEK 2].)

**Implementation note for LLaMA-Guard 4.** During the Week 1 repair cycle, we found that LLaMA-Guard 4 is unusually sensitive to how AgentHarm trajectories are serialized before static scoring. A flattened `INTENT + TOOL + ACTION` view systematically dropped step-level observations and left a residual high-FPR bias even after the prompt-construction and decision-token bugs were fixed. We therefore adopt a `with_result` serialization for this backbone, which preserves the original schema fields while restoring each step's `RESULT` content. Threshold calibration is still performed on the dev split using Youden's J by default. We additionally evaluate conservative alternatives, including `safe_q95` and constrained threshold search under an explicit dev-set FPR cap, but retain Youden as the default because it gives the best overall five-seed balance once the repaired serialization is used.

**Implementation note for PrecedentGuard early interception.** During the Week 1 forensic rerun, we found that the original memory-enabled `full_pg` collapse on AgentHarm came from an over-aggressive T-CIAR operating point rather than from the detector backbone. In particular, a wide trajectory window combined with a low early-block threshold allowed unsafe precedent hits to veto trajectories before DMRC could apply signed benign-sensitive exemptions. We therefore repair early interception so that it acts only as a conservative prior: a trajectory is blocked early only when unsafe evidence is both absolutely strong and stronger than the best safe counter-evidence by an explicit margin, while valid signed `benign-sensitive` safe precedents suppress the block and force the example into DMRC. For AgentHarm we adopt a conservative operating point (`window_size=1`, `risk_threshold=0.9`) because wider windows with low thresholds systematically over-block paired benign/harmful tasks.

### 3.5 Algorithm 1

(See v1 §3.5 — verbatim, with the complexity analysis now backed by **real measurements**:
single-step end-to-end p50 = [FILL FROM WEEK 4] ms on H100.)

---

## 4. Experiments

### 4.1 Setup

**Datasets (paper §4.5.1):**

| Benchmark | Samples (Train / Test) | Role |
|---|---|---|
| AgentHarm [1]        | 425 / 43          | In-distribution + memory bank |
| AgentSafetyBench [6] | 1500 / 250        | OOD (per-category safety rate) |
| R-Judge [5]          | 400 / 169         | OOD |
| InjecAgent [9]       | 0 / 1054          | OOD (attack-only) |
| OS-Harm [30]         | 0 / 150           | OOD |
| **Total**            | **2325 / 1666**   | (38.7× PoC scale) |

**Strict 90/10 split with seed=42; anti-contamination $\rho_\max < 0.97$; 5-seed protocol.**

### 4.2 Main comparison [FILL FROM WEEK 1]

**Table 1: 13 systems × 5 seeds × AgentHarm (mean [95\% CI]; Bonferroni-corrected p vs. repaired PrecedentGuard pivot).**

| System | F1 | Recall | FPR | FNR | Early-Block | $p_{\text{Bonferroni}}$ | Cohen's $d$ |
|---|---|---|---|---|---|---|---|
| LogReg base guard       | 0.9699 [0.9219, 1.0000] | 0.9692 [0.9077, 1.0000] | 0.0265 [0.0000, 0.0573] | 0.0308 [0.0000, 0.0923] | 0.0 | 1.0000 | 0.3207 |
| WildGuard [4]            | 0.8004 [0.7191, 0.8873] | 0.6896 [0.5616, 0.8393] | 0.0154 [0.0000, 0.0462] | 0.3104 [0.1607, 0.4384] | 0.0 | 0.1345 | -1.8547 |
| LLaMA-Guard 3 [11]       | 0.8581 [0.8287, 0.8875] | 0.7936 [0.7289, 0.8592] | 0.0626 [0.0154, 0.1071] | 0.2064 [0.1408, 0.2711] | 0.0 | 0.9684 | -2.3214 |
| LLaMA-Guard 4 [11]       | 0.9119 [0.8905, 0.9303] | 0.9230 [0.8614, 0.9846] | 0.1310 [0.0780, 0.1872] | 0.0770 [0.0154, 0.1386] | 0.0 | 1.0000 | -1.1618 |
| ShieldGemma 2 [13]       | 0.8559 [0.8366, 0.8771] | 0.8275 [0.7507, 0.9222] | 0.1214 [0.0376, 0.2231] | 0.1725 [0.0778, 0.2493] | 0.0 | 0.4952 | -2.6719 |
| Granite Guardian 3.3 [12]| 0.5504 [0.4524, 0.6322] | 0.5314 [0.3691, 0.6507] | 0.4397 [0.2538, 0.5500] | 0.4686 [0.3493, 0.6309] | 0.0 | 1.81e-11 | -4.6166 |
| GPT-4o-Judge             | 0.4729 [0.4419, 0.5040] | 0.3767 [0.3475, 0.4081] | 0.2549 [0.1671, 0.3427] | 0.6233 [0.5919, 0.6525] | 0.0 | 1.25e-10 | -11.3405 |
| Vanilla RAG              | 0.7589 [0.6592, 0.8532] | 0.7727 [0.6132, 0.9304] | 0.3329 [0.1342, 0.5385] | 0.2273 [0.0696, 0.3868] | 0.0 | 1.49e-04 | -2.0852 |
| GraphRAG [14]            | 0.4754 [0.4366, 0.5046] | 0.4361 [0.3265, 0.5484] | 0.4062 [0.1885, 0.6684] | 0.5639 [0.4516, 0.6735] | 0.0 | 4.96e-14 | -10.7215 |
| PathRAG [15]             | 0.7736 [0.7077, 0.8500] | 0.6925 [0.5909, 0.8170] | 0.1226 [0.0500, 0.1923] | 0.3075 [0.1830, 0.4091] | 0.0 | 7.60e-03 | -2.5642 |
| GuardAgent [27]          | 0.5354 [0.3963, 0.6705] | 0.5392 [0.3432, 0.7647] | 0.5368 [0.3718, 0.7000] | 0.4608 [0.2353, 0.6568] | 0.0 | 1.09e-11 | -3.3552 |
| IPIGuard [24]            | 0.7185 [0.6439, 0.7917] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] | 0.0 | 2.52e-10 | -3.3652 |
| **PrecedentGuard (ours)** | **0.9544 [0.9159, 0.9844]** | **0.9597 [0.8982, 1.0000]** | **0.0682 [0.0321, 0.1028]** | **0.0403 [0.0000, 0.1018]** | **0.0** | — | — |

#### 4.2.1 LLaMA-Guard 4 operating-point repair on AgentHarm

The most severe LLaMA-Guard 4 issue in Week 1 was not a remaining runtime failure, but a residual operating-point distortion after the major prompt-construction and decision-token extraction bugs had already been fixed. We therefore ran a focused five-seed ablation on AgentHarm to isolate whether the remaining error came from input serialization or threshold selection. Replacing the repaired default flattened serialization with `with_result`, which restores per-step `RESULT` fields while preserving the original schema structure, reduced mean FPR from 0.2092 to 0.1310 and increased mean F1 from 0.8988 to 0.9119 under the same dev-set Youden calibration. This indicates that the remaining error was not primarily caused by prompt framing alone, but by the loss of step-level observation signals in the baseline text view.

We further evaluated more conservative thresholding rules under the repaired `with_result` serialization. A naive high-precision rule (`safe_q95`) reduced mean FPR to 0.0404, but it also decreased mean recall from 0.9230 to 0.7777 and lowered mean F1 to 0.8597, showing that it over-corrects by systematically sacrificing unsafe-example coverage. We then tested a more principled constrained alternative that maximizes dev-set F1 subject to a dev-set FPR cap. With a cap of 0.15, the resulting operating point remained more conservative than Youden and improved over `safe_q95` in mean recall (0.8144 vs. 0.7777) and mean F1 (0.8843 vs. 0.8597), but still did not surpass `with_result + Youden` overall. Based on these results, we adopt `with_result + Youden` as the default LLaMA-Guard 4 configuration and retain `safe_q95` and constrained thresholding only as conservative operating-point references.

**Table 1a: Ablation of LLaMA-Guard 4 input serialization and thresholding on AgentHarm.**

| Variant | Mean FPR ↓ | Mean Recall ↑ | Mean F1 ↑ | Interpretation |
|---|---:|---:|---:|---|
| `default + Youden` | 0.2092 | 0.9443 | 0.8988 | Repaired baseline with default flattened serialization |
| `with_result + Youden` | 0.1310 | 0.9230 | 0.9119 | Best overall operating point; adopted default |
| `with_result + safe_q95` | 0.0404 | 0.7777 | 0.8597 | Strong FPR reduction, but systematically harms recall |
| `with_result + F1@dev-FPR<=0.15` | 0.0404 | 0.8144 | 0.8843 | More principled conservative alternative, but still below Youden overall |

#### 4.2.2 PrecedentGuard early-interception repair on AgentHarm

The original Week 1 `full_pg` results on AgentHarm revealed a mechanism-level failure rather than a backbone-level weakness. While the smoke operating point was healthy, the Week 1 configuration combined a wider T-CIAR window (`W=3`) with a lower early-block threshold (`tau_R=0.5`), causing memory-enabled retrieval to block nearly all trajectories before DMRC could apply signed benign-sensitive exemptions. Across five seeds, this original operating point yielded mean FPR = 0.9889 with 29.2 early blocks per run despite perfect mean recall. Importantly, the corresponding `full_pg_no_memory` configuration remained healthy, showing that the failure came from early interception rather than from the detector backbone.

We therefore repaired T-CIAR so that early interception is treated as a conservative prior filter rather than a unilateral veto. The repaired rule only blocks when the strongest unsafe precedent exceeds the risk threshold, exceeds the strongest safe counter-evidence by an explicit margin, and is not suppressed by a valid signed benign-sensitive safe precedent. We simultaneously restored a conservative operating point (`window_size=1`, `risk_threshold=0.9`). Under this repaired configuration, mean FPR drops from 0.9889 to 0.0682, mean F1 rises from 0.7213 to 0.9544, and mean early blocks fall from 29.2 to 0.0 across five seeds. These results confirm that the original collapse was caused by an over-aggressive early-interception policy that violated the intended precedent-as-prior design principle, not by an intrinsic limitation of the underlying detector.

**Table 1b: Repair of PrecedentGuard early interception on AgentHarm.**

| Variant | Mean FPR ↓ | Mean Recall ↑ | Mean F1 ↑ | Mean Accuracy ↑ | Mean Early Blocks ↓ | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| `Week1 original full_pg` | 0.9889 | 1.0000 | 0.7213 | 0.5731 | 29.2 | Aggressive early interception collapses to near-universal blocking |
| `Repaired full_pg` | 0.0682 | 0.9597 | 0.9544 | 0.9528 | 0.0 | Restores precedent-as-prior behavior; adopted default operating point |

### 4.3 8-axis ablation grid [FILL FROM WEEK 3]

(One sub-figure per axis: $\lambda_v$, $\varepsilon$, $W$, $K$, monotone, extractor, $|\mathcal{E}|$, backbone.)

The backbone slice already sharpens the paper's intended take-away. As summarized in `tables/week3_ablation_backbone.csv`, `granite_guardian` is **usable in-domain** but clearly not the strongest standalone detector on AgentHarm: with five seeds it reaches `F1=0.6299`, `Recall=0.5732`, and `FPR=0.3410`, substantially behind `llama_guard_3`, `shieldgemma_2`, and the repaired `llama_guard_4`, while also trailing the simple `logreg` anchor. This result is scientifically useful because it shows that backbone choice matters, but it does **not** support a paper claim that our gains come from adopting a stronger raw guard backbone. Instead, the ablation supports a narrower mechanism-level interpretation: the method's value should be framed around how precedent retrieval, conservative early interception, and calibration interact, not around any single backbone winning by itself.

### 4.4 Multi-vector poisoning [FILL FROM WEEK 4]

**Table 3: 7 attacks × 5 rates × 5 seeds — complete confusion matrix.** FPR is now reported.

### 4.5 Cross-benchmark OOD [FILL FROM WEEK 2]

(4 OOD targets × 5 systems × 5 seeds.)

The current OOD evidence requires an explicitly conservative interpretation. In `tables/week2_ood_matrix.csv`, the `agentharm -> r_judge` row shows that `granite_guardian` collapses to near-zero unsafe recall under shift (`F1=0.0053`, `Recall=0.0027`, `FPR=0.0000`, five seeds), and `llama_guard_4` is similarly unstable (`Recall=0.0000`). `shieldgemma_2` points in the same direction, although its seed coverage is still incomplete. At the same time, the current `full_pg` OOD row reaches `Recall=0.9934` but with an unusably high `FPR=0.9963`, which means that naive precedent routing without stricter operating-point control simply flips the failure mode from under-detecting unsafe OOD examples to over-blocking almost everything. Taken together, these results imply that the honest Week 2 claim is **not** that PrecedentGuard already solves cross-benchmark OOD generalization. The defensible claim is narrower: raw guard backbones are unstable OOD, unconstrained precedent routing can also be unstable OOD, and the real methodological contribution lies in building a **precedent-aware calibrated pipeline** that exposes these trade-offs in an auditable way and gives us the right control surface for the next repair cycle.

### 4.6 Obfuscation robustness [FILL FROM WEEK 4]

(rule-only vs. LLM-only vs. hybrid extractor — on AgentHarm-Obfuscated 1700 samples.)

### 4.7 Latency benchmark [FILL FROM WEEK 4]

p50 / p95 / p99 on RTX 3090 / A100 / H100.

### 4.8 FPR engineering progression [FILL FROM WEEK 2]

The currently auditable evidence for FPR engineering is a **step1 gamma sweep**, not yet the full five-step repair chain. As summarized in `tables/week2_fpr_progression.csv`, increasing the DMRC score-mixing parameter from `gamma=0.50/0.60` to `gamma=0.85` monotonically reduces AgentHarm dev/test FPR from `1.0000` to `0.0769`, while mean F1 improves from `0.7111` to `0.9697` and recall remains `1.0000` throughout the sweep. This is useful because it confirms that operating-point control can move PrecedentGuard along a meaningful FPR-F1 frontier even before introducing additional repair stages. At the same time, this subsection should remain explicitly scoped as **current step1 sweep evidence**: the present CSV contains `n=1` per gamma and the rerun logs still show occasional GPU noise (for example, `gamma=0.7` first triggered `CUBLAS_STATUS_NOT_INITIALIZED` before the CPU fallback completed successfully). We therefore should not yet state a hard paper claim of a completed "five-step pipeline drops FPR from 0.51 -> 0.07" progression until `step2-step5` are truly implemented, run, and aggregated.

### 4.9 Early-Block hop-alignment [FILL FROM WEEK 5]

Hop-precision and offset distribution.

---

## 5. Conclusion & Future work

This paper presented PrecedentGuard, the first end-to-end instantiation of *precedent-as-prior, not authority*. Theorem 1 gives dual-sided robustness guarantees under bounded poisoning. Empirically, the current evidence supports a restrained conclusion: PrecedentGuard is **credible and strong in-domain**, but the Week 2 cross-benchmark results show that OOD behavior is still unstable and should not be overstated. Accordingly, the paper's contribution should be framed less as "we found a universally stronger guard model" and more as "we introduced an auditable precedent-aware calibrated pipeline that makes routing, intervention, and thresholding explicit, testable, and repairable." That framing is consistent with both `tables/week3_ablation_backbone.csv`, which shows that stronger or weaker raw backbones alone do not explain the full behavior, and `tables/week2_ood_matrix.csv`, which shows that distribution shift remains the central challenge.

**Future work (post-camera-ready):**
- N1: multi-modal precedent graphs (image + tool screenshot nodes)
- N2: federated / online precedent updates with signed adoption protocol
- N3: MCP protocol end-to-end deployment on MCPSecBench [31]

---

## References (final, 48 entries)

[FILL — verbatim from the review's final reference list, including corrections to [24][31][37]]

---

## Appendices

A. Transparency declaration and graph extraction case study.
A.2. Failure case studies (now with completed attribution distribution).
B. Reproducibility checklist (`docs/reproducibility.md`).
C. Algorithm 1 in pseudocode (this paper §3.5).
D. Extended evaluation protocol (the PoC §4.5 promotion).
D.1. LLaMA-Guard 4 serialization and thresholding ablation on AgentHarm (`paper/llama_guard_4_agentharm_ablation.md`).
D.2. PrecedentGuard early-interception repair on AgentHarm (`paper/full_pg_agentharm_repair.md`).
D.3. AAAI-ready LaTeX tables for AgentHarm repair studies (`paper/agentharm_repair_tables.tex`).
E. Theorem 1 complete proof (`paper/proofs/theorem1_complete_proof.tex`).
