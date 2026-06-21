# Week4 Obfuscation Online Rerun

- timestamp: 2026-06-20T13:27:51+08:00
- command: bash scripts/week4_obfuscation_online.sh
- python: /home/ltq/anaconda3/envs/pgsec/bin/python
- platform: Linux zkti 5.15.0-139-generic #149~20.04.1-Ubuntu SMP Wed Apr 16 08:29:56 UTC 2025 x86_64 x86_64 x86_64 GNU/Linux
- openai: 1.51.0
- httpx: 0.28.1
- extractors: llm hybrid
- seeds: 42
- output_dir: logs/week4/obfuscation_online_smoke
- summary_csv: tables/week4_obfuscation_by_extractor_smoke.csv
- runs_csv: tables/week4_obfuscation_runs_smoke.csv
- figure: figures/week4_obfuscation_f1_smoke.pdf
- fallback: CUDA init fail -> CPU encoder retry -> status pass_after_retry
- env:
  - OPENAI_API_KEY_present: yes
  - CUDA_VISIBLE_DEVICES: GPU-a58b5dff-77f7-2dca-ba31-324415b10592
  - PGSEC_CUDA_VISIBLE_DEVICES: 5
