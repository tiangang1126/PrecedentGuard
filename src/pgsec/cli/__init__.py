"""Command-line entry points.

  python -m pgsec.cli.run_eval        --benchmark agentharm --system full_pg --seed 42
  python -m pgsec.cli.run_ablation    --axis lambda_v
  python -m pgsec.cli.run_poison      --attack agentpoison --rate 0.05
  python -m pgsec.cli.run_ood         --train agentharm --test r_judge
  python -m pgsec.cli.run_latency     --system full_pg --hardware H100
  python -m pgsec.cli.aggregate       --dir logs/week1
  python -m pgsec.cli.plot            --table tables/week1_main_comparison.csv
"""
