# Paper Section → Code Mapping

A cross-reference between the AAAI 2027 paper sections and the source files
that implement them. Use this to navigate the codebase as a reviewer.

| Paper Section | Concept | Implementation |
|---|---|---|
| §1.2 (governing principle) | Precedent-as-prior, not-authority | encoded in the trust-tier split (`core/memory.py`) + ε-clip (`core/calibration.py`) |
| §2.1  | Agent state `x_t = (u, c, o_t, τ_{1:t})` | `core/pipeline.py: _step_to_text` |
| §2.2  | Two-tier trust partition | `core/memory.py` (POISONABLE_FIELDS / SIGNED_FIELDS); `core/signing.py` (Ed25519 sign) |
| §3.1  | Precedent five-tuple `E_i=(M,G,T,L,C)` | `core/memory.py: Precedent` |
| §3.1  | Rule-based graph extractor | `core/graph_extractor.py: GraphExtractor` |
| §3.1.1| Hybrid (Rule → LLM Fallback) | `core/graph_extractor.py: HybridExtractor` |
| §3.1.1| NFKC + base64 pre-processing | `GraphExtractor.preprocess()` |
| §3.2  | CIAR (typed Jaccard) | `core/retrieval.py: typed_jaccard_similarity`, `CIAR` |
| §3.2 (D1/D2) | Typed edge as 1-hop WL | `_typed_edge_set()` includes (src_type, dst_type, rel) |
| §3.2  | WL-kernel upgrade-path comparison | `core/retrieval.py: WeisfeilerLehmanKernel` |
| §3.2  | T-CIAR sliding window | `core/retrieval.py: TCIAR` |
| §3.3.1 (i)-(vii) | DMRC pipeline | `core/calibration.py: DMRC.calibrate` |
| §3.3.1 (ii) | direction d_i ∈ {-1,0,+1}^K | `DMRC._direction_from_label` |
| §3.3.1 (iii) | mask m_i ∈ {0,1}^K | `DMRC._mask_from_L` |
| §3.3.1 (iv) | score fusion σ(α·cos + β·S_graph − γ) | `CIAR._stage2_rerank` |
| §3.3.1 (v) | ε-bounded clipping | `np.clip(delta_raw, -ε, +ε)` |
| §3.3.1 (vi)| monotone exemption | `delta_clipped[k] = min(0, ·)` |
| §3.3.2 | L_i & C_i decoupling | DMRC verifier downgrades mask on bad signature |
| §3.3.3 | Theorem 1 (FNR/FPR directional bound) | `paper/proofs/theorem1_complete_proof.tex` + `tests/test_theorem1.py` |
| §3.4   | ε calibration ε = 3·σ_z | `DMRC.calibrate_epsilon_from_logits` |
| §3.4   | Youden's J for τ_R | `evaluation/metrics.threshold_calibrate_youden` |
| §3.5 (Algorithm 1) | End-to-end inference | `core/pipeline.py: PrecedentGuard.infer_step / infer_trajectory` |
| §4.1   | 90/10 strict split + anti-contamination | `benchmarks/base_benchmark.train_test_split` |
| §4.1.1 (O1) | Intent oracle | `cli/_common.py: build_memory_from_samples` (uses ground-truth intent) |
| §4.2 Table 1 | Main matrix | `scripts/week1_main_matrix.sh` |
| §4.3 Table 2 | 6-row ablation | subset of `scripts/week3_ablation.sh` |
| §4.4 Table 3 | Poisoning | `scripts/week4_poison_latency.sh` |
| §4.5.1 | 9 benchmarks | `benchmarks/` (one .py per benchmark) |
| §4.5.2 | 10 strong baselines | `baselines/` (one .py per baseline) |
| §4.5.3 | Statistical methodology | `evaluation/statistics.py` |
| §4.5.4 | 8-axis ablation grid | `ablation/grid.py` + `configs/ablation/*.yaml` |
| §4.5.5 | 7 poisoning attacks | `attacks/` (one .py per attack) |
| §4.5.6 | Computational budget | `docs/six_week_gantt.md` |
| §5 #5  | WL-kernel upgrade | `retrieval.WeisfeilerLehmanKernel` (active toggle) |
| §5 #6  | Theorem 1 formal | `paper/proofs/theorem1_complete_proof.tex` |
| §5 #7  | Signature engineering | `core/signing.py` (Ed25519, WORM log) |
| §5 #8  | Hybrid extractor | `core/graph_extractor.py: HybridExtractor` |
| §5 #9  | AgentHarm-Obfuscated | `benchmarks/obfuscation.py` |
| §5 #10 | Cascaded intent eval | future — requires upstream classifier |
| §5 #11 | Hop-alignment precision | `evaluation/early_block.py` |
| §5 #12 | Latency benchmark | `evaluation/latency.py` + `cli/run_latency.py` |
| Appendix A.2 | Failure-case study | `audit_log` in `cli/run_eval.py` output |
| Appendix B   | Oral readiness roadmap | `docs/six_week_gantt.md` |
