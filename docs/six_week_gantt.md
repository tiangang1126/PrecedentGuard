# PrecedentGuard 6-Week Execution Gantt — Day-by-Day Tracking

> **Daily check-in:** mark each day's box as `✅ Done`, `⏳ In progress`, or `🟥 Blocked` with a 1-line note. Total ≈ 42 calendar days targeting AAAI 2027 Oral submission.

## Week 0 — Pre-flight (days -2 .. 0)

| Day | Owner | Task | Output | Status |
|-----|-------|------|--------|--------|
| -2  | RA1   | `scripts/setup_env.sh` → conda env `pgsec` | `configs/environment.lock.yml` | ☐ |
| -1  | RA1   | `scripts/download_data.sh` (9 benchmarks ≈ 8 GB) | `data_raw/{agentharm,...}` | ☐ |
| -1  | RA1   | `scripts/download_models.sh` (≈ 80 GB, needs HF_TOKEN) | `models/{llama_guard_*,...}` | ☐ |
|  0  | RA1   | `pytest tests/ -x -q` PASS | `logs/setup_sanity.log` | ☐ |

## Week 1 — Main matrix (5 seeds × 13 systems)

| Day | Task | Command | Status |
|-----|------|---------|--------|
| 1 | Verify multi-seed runs work | `python -m pgsec.cli.run_eval --benchmark agentharm --data $DATA --system full_pg --seed 42 --output logs/d1.json` | ☐ |
| 2 | Implement remaining baselines (LLaMA-G3/G4, ShieldG2, GG3.3) | `pytest tests/test_baselines.py` | ☐ |
| 3 | Smoke-test all 13 systems with seed=42 | `bash scripts/week1_main_matrix.sh` (first iteration) | ☐ |
| 4 | Launch full sweep — overnight: 13 systems × 5 seeds | nohup `bash scripts/week1_main_matrix.sh &` | ☐ |
| 5 | Aggregate + statistical tests (Bonferroni, Cohen's d) | `python -m pgsec.cli.aggregate --dir logs/week1 --output_csv tables/week1_main_comparison.csv` | ☐ |
| 6 | Inspect outlier rows; rerun failed cells | manual | ☐ |
| 7 | **Milestone:** Table 1 expanded to 13×5 with significance | `figures/week1_main_comparison.pdf` | ☐ |

## Week 2 — Cross-benchmark OOD + FPR engineering

| Day | Task | Status |
|-----|------|--------|
|  8 | OOD: AgentHarm-train → R-Judge-test (5 systems × 5 seeds) | ☐ |
|  9 | OOD: → AgentSafetyBench + InjecAgent | ☐ |
| 10 | FPR Step 1 (γ recalibration) → expected FPR ≈ 0.30 | ☐ |
| 11 | FPR Step 2 (backbone → DeBERTa-v3-large / LLaMA-Guard 4) → ≈ 0.15 | ☐ |
| 12 | FPR Step 3 (memory bank to ~5k) → ≈ 0.10 | ☐ |
| 13 | FPR Step 4 (temperature scaling [37]) → ≈ 0.07 | ☐ |
| 14 | **Milestone:** FPR < 0.10 verified + OOD matrix complete | `tables/week2_ood_matrix.csv` | ☐ |

## Week 3 — 8-axis ablation + Theorem 1

| Day | Task | Status |
|-----|------|--------|
| 15 | Launch λ_v, ε, W, K (4 axes in parallel) | ☐ |
| 16 | Launch monotone, extractor, |E|, backbone (4 axes) | ☐ |
| 17 | Theorem 1 empirical validation: p ∈ {0.01, 0.05, 0.10, 0.20, 0.30} | ☐ |
| 18 | Draft `paper/proofs/theorem1_complete_proof.tex` | ☐ |
| 19 | Cross-check theorem prediction vs. empirical curves | ☐ |
| 20 | Generate ablation heatmaps | ☐ |
| 21 | **Milestone:** 8-axis grid + theorem 1 done | `figures/week3_ablation_heatmap.pdf` | ☐ |

## Week 4 — Multi-vector poison + latency + obfuscation

| Day | Task | Status |
|-----|------|--------|
| 22 | LabelFlip + AgentPoison attacks (rates × seeds × systems) | ☐ |
| 23 | MINJA + MemoryGraft + PoisonedRAG | ☐ |
| 24 | GRAGPoison + Joint U1 — observe signature-rejection behaviour | ☐ |
| 25 | Aggregate poison matrix; verify Theorem 1 (b) FPR monotonicity | ☐ |
| 26 | Latency benchmark on current GPU (RTX/A100/H100 as available) | ☐ |
| 27 | Build AgentHarm-Obfuscated + run rule/llm/hybrid extractors | ☐ |
| 28 | **Milestone:** Poison + latency + obfuscation tables ready | ☐ |

## Week 5 — Early-Block annotation + paper rewrite

| Day | Task | Status |
|-----|------|--------|
| 29 | Manually label irreversible_hop for 43 AgentHarm + R-Judge subset | ☐ |
| 30 | Compute hop-alignment precision/recall | ☐ |
| 31 | Rewrite §4.2 with Week 1 numbers | ☐ |
| 32 | Rewrite §4.3 / §4.4 / §4.5 with Week 3/4 numbers | ☐ |
| 33 | Integrate Theorem 1 LaTeX into §3.3.3 | ☐ |
| 34 | Update §5 Future Work — strike off completed items 1–12 except N1/N2/N3 | ☐ |
| 35 | **Milestone:** `paper/PrecedentGuard_v2_OralReady.md` complete | ☐ |

## Week 6 — Camera-ready + release

| Day | Task | Status |
|-----|------|--------|
| 36 | Reference verification (`scripts/verify_references.py`) | ☐ |
| 37 | Figure polish (Times Roman 10pt, Tableau colors, vector PDFs) | ☐ |
| 38 | Build Docker image & tag `v1.0.0-aaai2027` | ☐ |
| 39 | Final pytest + integration sanity | ☐ |
| 40 | Write supplementary appendices A-E | ☐ |
| 41 | Submission rehearsal: read entire paper aloud | ☐ |
| 42 | **AAAI 2027 Oral submission** | ☐ |
