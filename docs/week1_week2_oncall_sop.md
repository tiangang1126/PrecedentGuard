# Week1 / Week2 On-Call SOP

## 1. Purpose

This SOP is for graduate students who need to watch the `smoke -> Week1 -> Week2` pipeline on the GPU server with unstable connectivity.

The core principle is:

1. Finish `smoke` acceptance first.
2. Start `Week1` main matrix only after `smoke` passes.
3. Start `Week2` only after `Week1` completes and outputs the expected tables/figures.

Do not run multiple overlapping copies of the same stage.

## 2. Working Directory

Always start from:

```bash
cd /home/ltq/project/PrecedentGuard/PrecedentGuard_v2
```

## 3. Core Files To Watch

### Smoke Acceptance

- Summary: `logs/smoke/week1_acceptance/summary_s42.tsv`
- Runner log: `logs/smoke/week1_acceptance/smoke_runner_s42.log`
- Per-system stderr:
  - `logs/smoke/week1_acceptance/full_pg_s42.stderr.log`
  - `logs/smoke/week1_acceptance/llama_guard_3_s42.stderr.log`
  - `logs/smoke/week1_acceptance/llama_guard_4_s42.stderr.log`
  - `logs/smoke/week1_acceptance/shieldgemma_2_s42.stderr.log`
  - `logs/smoke/week1_acceptance/wildguard_s42.stderr.log`

### Week1 Main Matrix

- Summary: `logs/week1/summary_matrix.tsv`
- Runner log: `logs/week1/week1_runner.log`
- Per-run stderr: `logs/week1/<system>_s<seed>.stderr.log`

### Week2 OOD / FPR

- Main script: `scripts/week2_ood_fpr.sh`
- Logs directory: `logs/week2/`
- Result tables: `tables/`

## 4. Required Rules

### Rule A: No duplicate runs

Do not start a second `smoke` or `Week1` run while one is already active.

Check first:

```bash
ps -ef | grep -E 'week1_smoke_acceptance.sh|week1_main_matrix.sh|week2_ood_fpr.sh|pgsec.cli.run_eval' | grep -v grep
```

### Rule B: Use summary first

Always decide status based on:

1. summary file
2. runner log
3. stderr log

Do not assume a run is stuck just because one model takes a long time.

### Rule C: Preserve evidence

Before any rerun, keep:

- summary file
- runner log
- stderr log
- generated json/csv/pdf outputs

## 5. Smoke Acceptance SOP

### 5.1 Start or resume observation

Check active screen sessions:

```bash
screen -ls
```

If the smoke session exists, reattach:

```bash
screen -r pg_smoke_baselines_cpufb_fix
```

If you only want logs:

```bash
tail -f logs/smoke/week1_acceptance/smoke_runner_s42.log
```

### 5.2 Standard monitoring commands

```bash
cat logs/smoke/week1_acceptance/summary_s42.tsv
tail -f logs/smoke/week1_acceptance/smoke_runner_s42.log
tail -n 80 logs/smoke/week1_acceptance/llama_guard_3_s42.stderr.log
ps -ef | grep -E 'week1_smoke_acceptance.sh|pgsec.cli.run_eval' | grep -v grep
```

### 5.3 Systems that must pass

The smoke stage is only considered complete when all five systems have final results:

1. `full_pg`
2. `llama_guard_3`
3. `llama_guard_4`
4. `shieldgemma_2`
5. `wildguard`

### 5.4 Valid final statuses

Acceptable:

- `pass`
- `pass_after_retry`

Not acceptable:

- `failed`
- `interrupted`
- long-running `running` with no log growth
- long-running `retrying_cpu_fallback` with no log growth

### 5.5 How to interpret common statuses

- `running`: the system is currently being evaluated.
- `retrying_cpu_fallback`: the GPU anti-contamination path hit CUDA/CUBLAS init failure and the script moved to CPU encoder fallback.
- `pass_after_retry`: fallback worked and the system finished successfully.
- `failed`: the system did not finish successfully even after retry logic.
- `interrupted`: the process received `INT/TERM/HUP` before completion.

### 5.6 What to do if a run looks slow

If a system is still in `running` or `retrying_cpu_fallback`:

1. Check whether the stderr log is still growing.
2. Check whether the process is still alive.
3. If both are true, keep waiting.

Commands:

```bash
wc -l logs/smoke/week1_acceptance/llama_guard_3_s42.stderr.log
tail -n 80 logs/smoke/week1_acceptance/llama_guard_3_s42.stderr.log
ps -ef | grep -E 'pgsec.cli.run_eval' | grep -v grep
```

### 5.7 What to do if a process disappears

If the process is gone but the status stays `running` or `retrying_cpu_fallback`:

1. Mark it as abnormal termination in your lab notes.
2. Preserve all logs.
3. Do not rerun the whole smoke suite.
4. Only rerun the failed system after confirming the reason.

### 5.8 Smoke completion checklist

Before moving to Week1, confirm:

- `summary_s42.tsv` contains all five systems.
- Every system is `pass` or `pass_after_retry`.
- No active `week1_smoke_acceptance.sh` process is left running.

Check:

```bash
column -t -s $'\t' logs/smoke/week1_acceptance/summary_s42.tsv
ps -ef | grep -E 'week1_smoke_acceptance.sh|pgsec.cli.run_eval' | grep -v grep
```

### 5.9 Archive smoke evidence

```bash
mkdir -p deliverables/smoke_week1
cp logs/smoke/week1_acceptance/summary_s42.tsv deliverables/smoke_week1/
cp logs/smoke/week1_acceptance/smoke_runner_s42.log deliverables/smoke_week1/
cp logs/smoke/week1_acceptance/*_s42.stderr.log deliverables/smoke_week1/
cp logs/smoke/week1_acceptance/*_s42.json deliverables/smoke_week1/ 2>/dev/null || true
```

## 6. Week1 Main Matrix SOP

### 6.1 Pre-start checklist

Do not start `Week1` until:

1. smoke acceptance has passed
2. smoke logs are archived
3. no old `Week1` process is still running

Check:

```bash
ps -ef | grep -E 'week1_main_matrix.sh|pgsec.cli.run_eval' | grep -v grep
```

### 6.2 Start Week1

```bash
bash scripts/week1_main_matrix.sh
```

### 6.3 Week1 monitoring commands

```bash
tail -f logs/week1/week1_runner.log
column -t -s $'\t' logs/week1/summary_matrix.tsv
ps -ef | grep -E 'week1_main_matrix.sh|pgsec.cli.run_eval' | grep -v grep
```

### 6.4 How to read Week1 statuses

`logs/week1/summary_matrix.tsv` is the source of truth.

Possible statuses:

- `running`
- `retrying_cpu_fallback`
- `pass`
- `pass_after_retry`
- `failed`
- `interrupted`
- `skipped_existing`
- `skipped_missing_model`

### 6.5 When Week1 is considered complete

Week1 is complete only when:

1. the matrix has no unresolved `running`
2. there are no `failed` runs in the required systems
3. these outputs exist:
   - `tables/week1_main_comparison.csv`
   - `figures/week1_main_comparison.pdf`

Check:

```bash
ls -lah tables/week1_main_comparison.csv
ls -lah figures/week1_main_comparison.pdf
column -t -s $'\t' logs/week1/summary_matrix.tsv
```

### 6.6 Week1 archive

```bash
mkdir -p deliverables/week1
cp logs/week1/summary_matrix.tsv deliverables/week1/
cp logs/week1/week1_runner.log deliverables/week1/
cp tables/week1_main_comparison.csv deliverables/week1/
cp figures/week1_main_comparison.pdf deliverables/week1/
```

## 7. Week2 OOD / FPR SOP

### 7.1 Pre-start checklist

Start Week2 only after Week1 completes successfully.

Also confirm the required OOD datasets exist:

```bash
ls -lah data_raw/R-Judge
ls -lah data_raw/AgentSafetyBench
ls -lah data_raw/InjecAgent
ls -lah data_raw/OS-Harm
```

### 7.2 Start Week2

```bash
bash scripts/week2_ood_fpr.sh
```

### 7.3 Week2 monitoring commands

```bash
ls -lah logs/week2
ls -lah tables
ps -ef | grep -E 'week2_ood_fpr.sh|pgsec.cli.run_eval|run_poison|run_latency' | grep -v grep
```

### 7.4 Week2 abnormal handling

If `CUBLAS_STATUS_NOT_INITIALIZED` or other CUDA init errors reappear:

1. do not restart the entire week immediately
2. identify the exact system and benchmark
3. preserve stderr and stage logs
4. evaluate whether it is a shared encoder issue or a model-loading issue

## 8. Suggested Monitoring Frequency

### Daytime

- Check summary every 10 minutes.
- Check runner log whenever a status does not change.

### Nighttime

- Check summary every 20 to 30 minutes.
- Only intervene if:
  - the process is gone
  - the status is unresolved
  - and the stderr log stops growing

## 9. Recommended Command Block

Use this block as the standard on-call toolbox:

```bash
cd /home/ltq/project/PrecedentGuard/PrecedentGuard_v2

screen -ls

cat logs/smoke/week1_acceptance/summary_s42.tsv
tail -f logs/smoke/week1_acceptance/smoke_runner_s42.log
tail -n 80 logs/smoke/week1_acceptance/llama_guard_3_s42.stderr.log

column -t -s $'\t' logs/week1/summary_matrix.tsv
tail -f logs/week1/week1_runner.log

ls -lah logs/week2
ls -lah tables

ps -ef | grep -E 'week1_smoke_acceptance.sh|week1_main_matrix.sh|week2_ood_fpr.sh|pgsec.cli.run_eval' | grep -v grep
```

## 10. Escalation Rule

Escalate to the project owner only if one of the following happens:

1. a required system ends with `failed`
2. a stage remains unresolved after logs stop growing and processes disappear
3. the expected final outputs are missing
4. multiple overlapping runs contaminated the same output directory

When escalating, provide:

1. summary file
2. runner log
3. stderr log of the failed system
4. exact command used
5. current process status from `ps -ef`

## 11. Final Sequence

Follow this order exactly:

1. wait for `smoke` to finish
2. verify all five smoke systems are `pass/pass_after_retry`
3. archive smoke outputs
4. start `Week1`
5. wait for `Week1` to complete
6. verify `tables/week1_main_comparison.csv` and `figures/week1_main_comparison.pdf`
7. archive Week1 outputs
8. start `Week2`
9. monitor OOD/FPR outputs and logs

Do not skip steps.
