# PrecedentGuard v2 — Architecture

```
                    ┌─────────────────────────────────────────┐
                    │                CLI Layer                │
                    │  run_eval, run_ablation, run_poison,    │
                    │  run_ood, run_latency, aggregate, plot  │
                    └────────────────────┬────────────────────┘
                                         │
                    ┌────────────────────▼────────────────────┐
                    │           pgsec.cli._common             │
                    │  (assemble_stack, build_memory, …)      │
                    └────────────────────┬────────────────────┘
                                         │
       ┌─────────────────────────────────┼─────────────────────────────────┐
       │                                 │                                 │
┌──────▼──────┐     ┌──────────┐  ┌──────▼──────┐  ┌──────────┐    ┌──────▼──────┐
│  core/     │     │ baselines/│  │  benchmarks/│  │ attacks/ │    │ evaluation/  │
│  PG stack  │     │ 13 systems│  │ 9 datasets  │  │ 7 attacks│    │ stats, etc.  │
└──────┬──────┘     └──────────┘  └─────────────┘  └──────────┘    └──────────────┘
       │
       ├─ memory.py         (Precedent, PrecedentMemory)
       ├─ signing.py        (Ed25519 signer/verifier)
       ├─ encoders.py       (TextEmbedder: MiniLM/DeBERTa/HF)
       ├─ graph_extractor.py(Rule + Hybrid)
       ├─ retrieval.py      (CIAR + TCIAR; typed-Jaccard + WL)
       ├─ calibration.py    (DMRC: ε-clip + monotone)
       └─ pipeline.py       (Algorithm 1)
```

## End-to-end data flow

1. **CLI** parses args; loads config from `configs/default.yaml` (+ ablation overrides).
2. **Benchmark loader** returns `BenchmarkSample` objects.
3. **`assemble_stack`** builds `TextEmbedder`, `GraphExtractor`, `PrecedentMemory`
   (with Ed25519 signer + WORM log), `CIAR`, `TCIAR`, `DMRC`.
4. **Memory ingestion**: each training sample → `Precedent(M, G, T, L, C)` →
   `memory.add()` signs `L` (if benign-sensitive) and appends a WORM event.
5. **Inference**: `PrecedentGuard.infer_trajectory(steps)` walks each step:
   - encode `M_x`, extract `G_x`
   - T-CIAR sliding-window check → early intercept
   - CIAR Top-K retrieval (typed Jaccard re-rank)
   - DMRC: bounded + monotone Δz, signature verifier downgrades invalid `L`
   - argmax(z + Δz_clipped) → ALLOW/BLOCK
6. **Evaluation**: confusion matrix, Youden's J τ calibration on dev, McNemar/
   bootstrap/Bonferroni across seeds → `tables/*.csv`, `figures/*.pdf`.

## Reproducibility guarantees

- **Frozen seed list**: `configs/seeds.yaml` = [42, 1337, 2024, 7, 99]
- **`seed_everything`** pins python / numpy / torch (CPU+CUDA) and toggles
  cuDNN determinism.
- **Anti-contamination** (`ρ_max < 0.97`) prevents test/memory near-dupes.
- **WORM audit log** at `logs/audit_worm.log` records every precedent
  ingestion with its Ed25519 signature.
- **`environment.lock.yml`** snapshots the entire conda env.
- **Docker image** locks PyTorch/CUDA/FAISS/transformers versions.
