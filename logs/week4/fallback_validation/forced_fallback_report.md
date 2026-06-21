# Week4 Forced Fallback Validation

This artifact forces a synthetic CUDA initialization failure on the first
attempt, then verifies that the Week4 CPU fallback retry completes and writes
the expected JSON outputs.

## Summary TSV

```
case	status	final_config	output_json	stderr_log
poison	pass_after_retry	configs/full_pg_repair_cpu.yaml	logs/week4/fallback_validation/forced_poison_full_pg_s42.json	logs/week4/fallback_validation/forced_poison_full_pg_s42.stderr.log
latency	pass_after_retry	configs/full_pg_repair_cpu.yaml	logs/week4/fallback_validation/forced_latency_full_pg_s42.json	logs/week4/fallback_validation/forced_latency_full_pg_s42.stderr.log
```

## Poison Check

- Output: `logs/week4/fallback_validation/forced_poison_full_pg_s42.json`
- Window: `1`
- Early blocks: `0`
- FPR: `0.0769`
- F1: `0.9697`

## Latency Check

- Output: `logs/week4/fallback_validation/forced_latency_full_pg_s42.json`
- Window: `1`
- p50/p95/p99: `26.30/32.25/34.04 ms`
