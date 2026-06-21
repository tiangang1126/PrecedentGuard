# Week4 执行与验收手册

## 1. 目的

本手册面向执行 `Week4` 扩展实验的研究生，目标是把 `poison / latency / obfuscation` 三条实验链做成可重复执行、可恢复、可验收的稳定流程。

本手册覆盖以下内容：

- 启动命令
- 日志与产物路径
- CPU fallback 判据与处理逻辑
- `poison / latency / obfuscation` 的阶段性验收标准
- 任务运行中的监控命令

## 2. 工作目录

所有命令默认从以下目录启动：

```bash
cd /home/ltq/project/PrecedentGuard/PrecedentGuard_v2
```

## 3. 核心原则

1. 先确认 `Week4` smoke 已通过，再启动全量。
2. 同一时间只允许一份 `Week4` 全量脚本实例在运行。
3. 优先保留证据，不要在未归档日志前直接覆盖重跑。
4. 遇到 CUDA 初始化失败，优先依赖脚本内置 CPU fallback，不要手工改坏论文配置。

## 4. 启动前检查

### 4.1 Smoke 结果必须已存在

至少确认以下两个文件已经成功生成：

- `logs/week4/smoke_full_pg_poison_s42.json`
- `logs/week4/smoke_full_pg_latency_s42.json`

最低验收要求：

- `config_summary.window == 1`
- `poison.metrics.early_blocks == 0`
- `poison.metrics.fpr` 没有接近 1.0
- `latency` 能正常输出 `p50_ms / p95_ms / p99_ms`

### 4.2 不允许重复启动

启动前先查是否已有老进程：

```bash
ps -ef | grep -E 'week4_poison_latency.sh|pgsec.cli.run_poison|pgsec.cli.run_latency|pgsec.cli.run_eval' | grep -v grep
```

如果已经有 `week4_poison_latency.sh` 在跑，不要再开第二份。

## 5. 标准启动命令

### 5.1 前台启动

```bash
bash scripts/week4_poison_latency.sh
```

### 5.2 后台启动并保留总日志

```bash
mkdir -p logs/week4
bash scripts/week4_poison_latency.sh > logs/week4/week4_full_run.stdout.log 2>&1
```

## 6. Week4 产物结构

### 6.1 Poisoning

- 主目录：`logs/week4/poison/`
- 单任务结果：`logs/week4/poison/<attack>_<system>_r<rate>_s<seed>.json`
- 单任务错误日志：`logs/week4/poison/<attack>_<system>_r<rate>_s<seed>.stderr.log`
- 聚合表：`tables/week4_poison_matrix.csv`
- 图：`figures/week4_poison_robustness.pdf`

理论总任务数：

- 攻击数：`7`
- 比例数：`5`
- 系统数：`3`
- seed 数：`5`
- 合计：`7 x 5 x 3 x 5 = 525`

### 6.2 Latency

- 主目录：`logs/week4/latency/`
- 单系统结果：`logs/week4/latency/<system>.json`
- 单系统错误日志：`logs/week4/latency/<system>.stderr.log`
- 聚合表：`tables/week4_latency.csv`
- 图：`figures/week4_latency_p50_p95_p99.pdf`

理论任务数：

- `full_pg llama_guard_3 llama_guard_4 shieldgemma_2 granite_guardian logreg vanilla_rag`

注意：若某些本地模型目录不存在，脚本会自动跳过。

### 6.3 Obfuscation

- 主目录：`logs/week4/obfuscation/`
- 单结果：`logs/week4/obfuscation/<extractor>_s<seed>.json`
- 聚合表：`tables/week4_obfuscation.csv`

理论总任务数：

- extractor：`rule llm hybrid`
- seed：`42 1337 2024 7 99`
- 合计：`3 x 5 = 15`

## 7. CPU Fallback 机制

### 7.1 当前逻辑

`scripts/week4_poison_latency.sh` 已内置自动重试逻辑：

1. 先按系统原始配置执行
2. 若 stderr 命中 CUDA 初始化失败特征
3. 自动切换 CPU fallback 配置
4. 重新执行当前任务

### 7.2 Fallback 判据

脚本当前识别以下错误模式：

- `CUBLAS_STATUS_NOT_INITIALIZED`
- `CUDA error`
- `cudaGetDeviceCount`
- `torch._C._cuda_init`
- `Error 304`
- `CUDA initialization: Unexpected error`
- `OS call failed or operation not supported on this OS`

### 7.3 Fallback 配置来源

- `full_pg`：优先使用 `configs/full_pg_repair_cpu.yaml`
- 其他系统：根据各自原始配置动态生成 CPU fallback 配置到 `logs/week4/cpu_fallback_configs/`

### 7.4 如何确认 fallback 已生效

查看单任务 stderr：

```bash
tail -n 80 logs/week4/poison/label_flip_full_pg_r0p01_s42.stderr.log
```

如果出现类似行，则说明 fallback 生效：

```text
[retry] pgsec.cli.run_poison system=full_pg hit CUDA/CUBLAS init issue; retrying with CPU encoder fallback config=configs/full_pg_repair_cpu.yaml
```

## 8. 运行中监控命令

### 8.1 观察总日志

```bash
tail -f logs/week4/week4_full_run.stdout.log
```

### 8.2 查看活跃进程

```bash
ps -ef | grep -E 'week4_poison_latency.sh|pgsec.cli.run_poison|pgsec.cli.run_latency|pgsec.cli.run_eval' | grep -v grep
```

### 8.3 统计 poison 进度

```bash
find logs/week4/poison -maxdepth 1 -name '*.json' | wc -l
find logs/week4/poison -maxdepth 1 -name '*.stderr.log' | wc -l
```

判断方法：

- `json` 数量表示已成功落盘的任务数
- `stderr.log` 数量通常与已开始执行的任务数接近

### 8.4 统计 latency 进度

```bash
find logs/week4/latency -maxdepth 1 -name '*.json' | wc -l
find logs/week4/latency -maxdepth 1 -name '*.stderr.log' | wc -l
```

### 8.5 统计 obfuscation 进度

```bash
find logs/week4/obfuscation -maxdepth 1 -name '*.json' | wc -l
```

## 9. 阶段性验收标准

### 9.1 Poisoning 阶段

随机抽查 `full_pg` 结果文件，例如：

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path('logs/week4/poison/label_flip_full_pg_r0p01_s42.json')
d = json.loads(p.read_text())
print(d['config_summary'])
print(d['metrics'])
PY
```

重点看：

- `config_summary.window == 1`
- `metrics.early_blocks` 不出现异常高值
- `metrics.fpr` 不回到旧版接近全拦截的状态

### 9.2 Latency 阶段

抽查：

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path('logs/week4/latency/full_pg.json')
d = json.loads(p.read_text())
print(d['config_summary'])
print({k: d[k] for k in ['hardware', 'p50_ms', 'p95_ms', 'p99_ms']})
PY
```

重点看：

- `config_summary.window == 1`
- 文件结构完整
- `p50_ms / p95_ms / p99_ms` 都存在

### 9.3 Obfuscation 阶段

抽查：

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path('logs/week4/obfuscation/rule_s42.json')
d = json.loads(p.read_text())
print(d['metrics'])
PY
```

重点看：

- 文件非空
- `metrics` 字段完整
- 没有因错误配置把 `full_pg` 拉回旧 operating point

## 10. 异常处理规则

### 10.1 允许继续观察的状态

- 某个单任务仍在写 stderr
- 某个单任务刚经历 `retrying with CPU encoder fallback`
- `poison` 数量持续增长，但 `latency / obfuscation` 尚未开始

这些都属于正常执行过程，不要急于中断。

### 10.2 必须介入的状态

- 顶层 `week4_poison_latency.sh` 进程消失
- 长时间没有新增 JSON，也没有 stderr 增长
- 同一路径反复 fallback 后仍没有任何 JSON 落盘
- 产出的 JSON 中 `config_summary.window` 回退成 `3`

### 10.3 介入前必须保留的证据

- `logs/week4/week4_full_run.stdout.log`
- 对应任务的 `stderr.log`
- 已生成的 JSON / CSV / PDF

不要先删日志再排查。

## 11. Fallback 分支的机械化验证

如需专门验证 fallback 分支，而不是等真实 GPU 异常再碰运气，可运行：

```bash
bash scripts/week4_fallback_validation.sh
```

产物目录：

- `logs/week4/fallback_validation/`

关键文件：

- `forced_fallback_report.md`
- `summary.tsv`
- `forced_poison_full_pg_s42.json`
- `forced_latency_full_pg_s42.json`

此脚本会受控模拟一次 CUDA 初始化失败，然后验证 CPU retry 是否成功完成并落盘。

## 12. Week4 完成标准

Week4 可以判定为完成，当且仅当以下条件同时满足：

1. `tables/week4_poison_matrix.csv` 已生成
2. `tables/week4_latency.csv` 已生成
3. `tables/week4_obfuscation.csv` 已生成
4. `figures/week4_poison_robustness.pdf` 已生成
5. `figures/week4_latency_p50_p95_p99.pdf` 已生成
6. 抽查 `full_pg` 结果时，`config_summary.window == 1`
7. 至少一份 stderr 证据可证明 fallback 在需要时能工作，或 fallback 验证脚本留档齐全

## 13. 建议归档

Week4 结束后建议归档：

```bash
mkdir -p deliverables/week4
cp -r logs/week4 deliverables/week4/
cp tables/week4_*.csv deliverables/week4/ 2>/dev/null || true
cp figures/week4_*.pdf deliverables/week4/ 2>/dev/null || true
cp docs/week4_execution_acceptance_sop.md deliverables/week4/
```
