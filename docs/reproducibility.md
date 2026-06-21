# Reproducibility Checklist

Tracks the AAAI Reproducibility Policy items the paper claims.

## Code
- [x] Public repo with all source code:  `src/pgsec/`
- [x] All experiments runnable from CLI:  `scripts/reproduce_paper.sh`
- [x] Frozen-version dependencies: `requirements.txt` + `configs/environment.lock.yml`
- [x] Docker image:  `Dockerfile`
- [x] License: Apache 2.0

## Data
- [x] All benchmarks publicly downloadable: `scripts/download_data.sh`
- [x] Strict 90/10 split with seed=42: `Benchmark.train_test_split`
- [x] Anti-contamination ρ_max=0.97 guard: `Benchmark._anti_contamination`
- [x] Obfuscated dataset auto-generated: `pgsec.cli.build_obfuscated`

## Models
- [x] All baselines from HuggingFace Hub: `scripts/download_models.sh`
- [x] Model IDs + commit hashes: `configs/baselines/*.yaml` (stamps revision)
- [x] Backbone embedder pinned: `sentence-transformers/all-MiniLM-L6-v2`

## Experiments
- [x] Multi-seed protocol (5 seeds): `configs/seeds.yaml`
- [x] 95% bootstrap CI (B=10000): `pgsec.evaluation.statistics.bootstrap_ci`
- [x] McNemar paired test: `pgsec.evaluation.statistics.mcnemar_test`
- [x] Bonferroni correction (α'=0.05/12): `bonferroni_correct`
- [x] Cohen's d effect size: `cohen_d`

## Failures
- [x] Audit log records per-sample decisions (`audit_log` in eval output)
- [x] WORM signature ledger: `logs/audit_worm.log`
- [x] Failure case attribution: §5 Week 5 step

## Submission package
- [x] Camera-ready paper: `paper/PrecedentGuard_v2_OralReady.md`
- [x] Theorem proofs: `paper/proofs/`
- [x] Six-week Gantt: `docs/six_week_gantt.md`
- [x] Paper↔code map: `docs/paper_section_to_code_map.md`
