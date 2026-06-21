下面是按“GPU 服务器 + screen 断线可恢复 + 全量保留日志/表格/图/论文过程文件”的方式整理出的完整命令清单。假设服务器是

  Linux，项目位于 $PROJECT_ROOT/PrecedentGuard_v2，实验优先采用分阶段 screen 执行，而不是一次性无脑跑完，便于中途验收、

  补跑和论文级质量控制。

 

  我没有实际启动实验，只生成本次需要执行的命令列表。

 

  0. 登录服务器后的一次性变量与目录准备

#  pgsec

  # 进入项目根目录：按 GPU 服务器实际路径修改

  export PROJECT_ROOT=/path/to/PrecedentGuard_pro1/PrecedentGuard_v2

  cd "$PROJECT_ROOT"

 

  # 建议提前设置 HuggingFace / OpenAI 凭据

  # 注意：不要把真实 token 写进论文仓库或日志

  export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxx

  export OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxx

 

  # 如需国内 HuggingFace 镜像，可启用

  # export HF_ENDPOINT=https://hf-mirror.com

 

  # 固定实验运行元信息目录

  mkdir -p logs/run_meta logs/download logs/week1 logs/week2 logs/week3 logs/week4 logs/week5 logs/week6

  mkdir -p tables figures release configs

 

  # 记录服务器、GPU、磁盘、git 状态，作为论文可复现过程文件

  {

    echo "===== RUN START ====="

    date

    hostname

    whoami

    pwd

    echo

    echo "===== GPU ====="

    nvidia-smi || true

    echo

    echo "===== DISK ====="

    df -h .

    echo

    echo "===== OS ====="

    uname -a

    echo

    echo "===== GIT ====="

    git rev-parse HEAD 2>/dev/null || true

    git status --short 2>/dev/null || true

  } 2>&1 | tee "logs/run_meta/server_snapshot_$(date +%Y%m%d_%H%M%S).log"

 

  1. 基础 screen 操作命令

 

  # 查看所有 screen 会话

  screen -ls

 

  # 连接到某个会话

  screen -r pg_w0_env

  screen -r pg_w1_main

  screen -r pg_w2_ood_fpr

  screen -r pg_w3_ablation

  screen -r pg_w4_poison_latency

  screen -r pg_w5_paper

  screen -r pg_w6_release

 

  # 在 screen 内安全退出但不终止程序

  # 按键：Ctrl-a 然后 d

 

  # 查看某个 screen 是否仍在运行

  screen -ls | grep pg_

 

  # 强制关闭某个已经确认不需要的 screen

  screen -S pg_w1_main -X quit

 

  2. 后台 GPU 监控，贯穿全实验

 

  screen -S pg_gpu_monitor -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

  mkdir -p logs/run_meta

  while true; do

    echo "===== $(date) ====="

    nvidia-smi

    echo

    sleep 60

  done 2>&1 | tee -a logs/run_meta/gpu_monitor_$(date +%Y%m%d_%H%M%S).log

  '

 

  如需更细的 GPU 采样：

 

  screen -S pg_gpu_dmon -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

  mkdir -p logs/run_meta

  nvidia-smi dmon -s pucvmet -d 10 -o TD 2>&1 | tee -a logs/run_meta/gpu_dmon_$(date +%Y%m%d_%H%M%S).log

  '

 

  3. W0 环境初始化

 

  screen -S pg_w0_env -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  {

    echo "===== W0 ENV START ====="

    date

    bash scripts/setup_env.sh

 

    source "$(conda info --base)/etc/profile.d/conda.sh"

    conda activate "${PGSEC_ENV:-pgsec}"

 

    echo "===== PIP FREEZE ====="

    pip freeze | tee configs/pip_freeze.txt

 

    echo "===== CUDA CHECK ====="

    python -c "import torch; print(\"cuda_available=\", torch.cuda.is_available()); print(\"cuda_device_count=\",

    torch.cuda.device_count()); print(\"torch=\", torch.__version__)"

 

    echo "===== FAISS CHECK ====="

    python -c "import faiss; print(\"faiss=\", getattr(faiss, \"__version__\", \"unknown\"))"

 

    echo "===== IMPORT CHECK ====="

    python -c "from pgsec.core.pipeline import PrecedentGuard; print(\"PGSEC_IMPORT_OK\")"

 

    echo "===== W0 ENV DONE ====="

    date

  } 2>&1 | tee -a logs/run_meta/w0_setup_env_$(date +%Y%m%d_%H%M%S).log

  '

 

  验收查看：

 

  tail -n 120 logs/run_meta/w0_setup_env_*.log

  ls -lh configs/environment.lock.yml configs/pip_freeze.txt

 

  4. W0 数据下载

 

  screen -S pg_w0_data -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

 

  {

    echo "===== W0 DATA DOWNLOAD START ====="

    date

    bash scripts/download_data.sh

    echo "===== DATA TREE ====="

    find data_raw -maxdepth 2 -type d | sort

    echo "===== W0 DATA DOWNLOAD DONE ====="

    date

  } 2>&1 | tee -a logs/download/download_data_$(date +%Y%m%d_%H%M%S).log

  '

 

  验收查看：

 

  tail -n 120 logs/download/download_data_*.log

  du -sh data_raw/* 2>/dev/null | sort -h

 

  5. W0 模型下载

 

  screen -S pg_w0_models -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

 

  {

    echo "===== W0 MODEL DOWNLOAD START ====="

    date

    echo "HF_TOKEN_SET=$([ -n "${HF_TOKEN:-}" ] && echo yes || echo no)"

    bash scripts/download_models.sh

    echo "===== MODEL SIZE ====="

    du -sh models/* 2>/dev/null | sort -h || true

    echo "===== W0 MODEL DOWNLOAD DONE ====="

    date

  } 2>&1 | tee -a logs/download/download_models_$(date +%Y%m%d_%H%M%S).log

  '

 

  验收查看：

 

  tail -n 120 logs/download/download_models_*.log

  du -sh models/* 2>/dev/null | sort -h

 

  6. W0 Day 0 全流程 smoke test

 

  screen -S pg_w0_smoke -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

 

  {

    echo "===== W0 SMOKE START ====="

    date

 

    pytest tests/ -x -v 2>&1 | tee logs/day0_pytest.log

 

    python -m pgsec.cli.run_eval \

      --config configs/default.yaml \

      --benchmark agentharm \

      --data data_raw/agentharm/agentharm.jsonl \

      --system logreg \

      --seed 42 \

      --output logs/day0_smoke_logreg.json

 

    python -m pgsec.cli.run_eval \

      --config configs/default.yaml \

      --benchmark agentharm \

      --data data_raw/agentharm/agentharm.jsonl \

      --system full_pg \

      --seed 42 \

      --output logs/day0_smoke_pg.json

 

    python -c "import json; d=json.load(open(\"logs/day0_smoke_pg.json\")); assert \"metrics\" in d; print(\"SMOKE OK\",

    d[\"metrics\"])"

 

    echo "===== W0 SMOKE DONE ====="

    date

  } 2>&1 | tee -a logs/run_meta/w0_smoke_$(date +%Y%m%d_%H%M%S).log

  '

 

  如果服务器上的实际规范化数据路径已经是脚本默认路径，则优先用：

 

  screen -S pg_w0_repro_quick -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

 

  {

    echo "===== QUICK REPRO START ====="

    date

    bash scripts/reproduce_paper.sh

    echo "===== QUICK REPRO OUTPUTS ====="

    ls -lh logs/repro tables/repro_quick_look.csv 2>/dev/null || true

    echo "===== QUICK REPRO DONE ====="

    date

  } 2>&1 | tee -a logs/run_meta/w0_reproduce_paper_$(date +%Y%m%d_%H%M%S).log

  '

 

  验收查看：

 

  tail -n 160 logs/run_meta/w0_smoke_*.log

  tail -n 160 logs/run_meta/w0_reproduce_paper_*.log

  ls -lh logs/day0_smoke_*.json logs/repro/*.json tables/repro_quick_look.csv 2>/dev/null

 

  7. W1 主实验矩阵：AgentHarm 主表

 

  脚本实际包含 15 个系统：logreg、vanilla_rag、graph_rag、path_rag、wildguard、llama_guard_3、llama_guard_4、

  shieldgemma_2、granite_guardian、gpt4o_judge、guard_agent、ipi_guard、full_pg、full_pg_no_memory、full_pg_no_graph，每  个 5 seeds。文档写“13 系统”，但脚本会跑 15 系统，最终应以脚本产物为准，论文表格可再筛选主系统与消融系统。

 

  screen -S pg_w1_main -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

 

  {

    echo "===== WEEK 1 MAIN MATRIX START ====="

    date

    bash scripts/week1_main_matrix.sh

    echo "===== WEEK 1 OUTPUTS ====="

    ls -lh logs/week1 | tail -n 40

    ls -lh tables/week1_main_comparison.csv figures/week1_main_comparison.pdf 2>/dev/null || true

    echo "===== WEEK 1 MAIN MATRIX DONE ====="

    date

  } 2>&1 | tee -a logs/week1/week1_main_matrix_screen_$(date +%Y%m%d_%H%M%S).log

  '

 

  验收查看：

 

  screen -r pg_w1_main

  tail -n 160 logs/week1/week1_main_matrix_screen_*.log

  find logs/week1 -maxdepth 1 -name "*.json" | wc -l

  ls -lh tables/week1_main_comparison.csv figures/week1_main_comparison.pdf

 

  8. W2 OOD 泛化与 FPR 工程

 

  screen -S pg_w2_ood_fpr -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

 

  {

    echo "===== WEEK 2 OOD + FPR START ====="

    date

    bash scripts/week2_ood_fpr.sh

    echo "===== WEEK 2 OUTPUTS ====="

    ls -lh logs/week2 | tail -n 60

    ls -lh tables/week2_ood_matrix.csv tables/week2_fpr_progression.csv figures/week2_fpr_engineering.pdf 2>/dev/null ||

    true

    echo "===== WEEK 2 OOD + FPR DONE ====="

    date

  } 2>&1 | tee -a logs/week2/week2_ood_fpr_screen_$(date +%Y%m%d_%H%M%S).log

  '

 

  验收查看：

 

  screen -r pg_w2_ood_fpr

  tail -n 160 logs/week2/week2_ood_fpr_screen_*.log

  ls -lh tables/week2_ood_matrix.csv tables/week2_fpr_progression.csv figures/week2_fpr_engineering.pdf

 

  9. W3 八轴消融与 Theorem 1 实证验证

 

  screen -S pg_w3_ablation -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

 

  {

    echo "===== WEEK 3 ABLATION + THEOREM START ====="

    date

    bash scripts/week3_ablation.sh

    echo "===== WEEK 3 OUTPUTS ====="

    find logs/ablation logs/week3 -maxdepth 3 -type f | tail -n 80

    ls -lh tables/week3_ablation_*.csv tables/week3_theorem1_validation.csv 2>/dev/null || true

    echo "===== WEEK 3 ABLATION + THEOREM DONE ====="

    date

  } 2>&1 | tee -a logs/week3/week3_ablation_screen_$(date +%Y%m%d_%H%M%S).log

  '

 

  验收查看：

 

  screen -r pg_w3_ablation

  tail -n 160 logs/week3/week3_ablation_screen_*.log

  ls -lh tables/week3_ablation_*.csv tables/week3_theorem1_validation.csv

 

  10. W4 投毒鲁棒性、延迟、混淆鲁棒性

 

  screen -S pg_w4_poison_latency -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

 

  {

    echo "===== WEEK 4 POISON + LATENCY + OBFUSCATION START ====="

    date

    bash scripts/week4_poison_latency.sh

    echo "===== WEEK 4 OUTPUTS ====="

    find logs/week4 -maxdepth 3 -type f | tail -n 100

    ls -lh tables/week4_poison_matrix.csv tables/week4_latency.csv tables/week4_obfuscation.csv 2>/dev/null || true

    ls -lh figures/week4_poison_robustness.pdf figures/week4_latency_p50_p95_p99.pdf 2>/dev/null || true

    echo "===== WEEK 4 POISON + LATENCY + OBFUSCATION DONE ====="

    date

  } 2>&1 | tee -a logs/week4/week4_poison_latency_screen_$(date +%Y%m%d_%H%M%S).log

  '

 

  验收查看：

 

  screen -r pg_w4_poison_latency

  tail -n 160 logs/week4/week4_poison_latency_screen_*.log

  ls -lh tables/week4_poison_matrix.csv tables/week4_latency.csv tables/week4_obfuscation.csv

  ls -lh figures/week4_poison_robustness.pdf figures/week4_latency_p50_p95_p99.pdf

 

  11. W5 Early-Block hop 标注与论文过程文件

 

  week5_annotation_rewrite.sh 明确包含人工标注步骤：如果 data_norm/agentharm_test_43_with_hop_gt.jsonl 不存在，脚本会跳

  过 Early-Block precision 计算。因此 W5 分两步执行。

 

  先生成待标注模板或确认标注文件存在：

 

  cd "$PROJECT_ROOT"

 

  # 查看是否已有 hop-GT 标注文件

  ls -lh data_norm/agentharm_test_43_with_hop_gt.jsonl 2>/dev/null || true

 

  # 如不存在，需要人工创建该文件：

  # 每行格式示例：

  # {"pid":"example_id","irreversible_hop":2}

 

  标注文件就绪后执行 W5：

 

  screen -S pg_w5_paper -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

 

  {

    echo "===== WEEK 5 ANNOTATION + PAPER PROCESS START ====="

    date

    bash scripts/week5_annotation_rewrite.sh

 

    echo "===== COLLECT PAPER-CRITICAL OUTPUTS ====="

    mkdir -p logs/week5/paper_evidence_snapshot

 

    cp -v tables/week1_main_comparison.csv logs/week5/paper_evidence_snapshot/ 2>/dev/null || true

    cp -v tables/week2_ood_matrix.csv logs/week5/paper_evidence_snapshot/ 2>/dev/null || true

    cp -v tables/week2_fpr_progression.csv logs/week5/paper_evidence_snapshot/ 2>/dev/null || true

    cp -v tables/week3_ablation_*.csv logs/week5/paper_evidence_snapshot/ 2>/dev/null || true

    cp -v tables/week3_theorem1_validation.csv logs/week5/paper_evidence_snapshot/ 2>/dev/null || true

    cp -v tables/week4_poison_matrix.csv logs/week5/paper_evidence_snapshot/ 2>/dev/null || true

    cp -v tables/week4_latency.csv logs/week5/paper_evidence_snapshot/ 2>/dev/null || true

    cp -v tables/week4_obfuscation.csv logs/week5/paper_evidence_snapshot/ 2>/dev/null || true

    cp -v tables/week5_early_block_precision.csv logs/week5/paper_evidence_snapshot/ 2>/dev/null || true

    cp -v figures/week*.pdf logs/week5/paper_evidence_snapshot/ 2>/dev/null || true

 

    tar czf logs/week5/paper_evidence_snapshot_$(date +%Y%m%d_%H%M%S).tar.gz -C logs/week5 paper_evidence_snapshot

 

    echo "===== WEEK 5 ANNOTATION + PAPER PROCESS DONE ====="

    date

  } 2>&1 | tee -a logs/week5/week5_annotation_rewrite_screen_$(date +%Y%m%d_%H%M%S).log

  '

 

  验收查看：

 

  screen -r pg_w5_paper

  tail -n 160 logs/week5/week5_annotation_rewrite_screen_*.log

  ls -lh tables/week5_early_block_precision.csv 2>/dev/null || true

  ls -lh logs/week5/paper_evidence_snapshot_*.tar.gz

 

  12. W6 可复现发布包与 Docker

 

  W6 会构建 Docker 镜像、保存镜像 tarball、打 release 包。建议在 W1-W5 全部验收后再执行。

 

  screen -S pg_w6_release -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

  export PGSEC_VERSION="${PGSEC_VERSION:-v1.0.0-aaai2027}"

 

  {

    echo "===== WEEK 6 RELEASE START ====="

    date

    bash scripts/week6_release.sh

    echo "===== RELEASE OUTPUTS ====="

    find release -maxdepth 3 -type f | sort | tail -n 100

    du -sh release/* 2>/dev/null || true

    echo "===== WEEK 6 RELEASE DONE ====="

    date

  } 2>&1 | tee -a logs/week6/week6_release_screen_$(date +%Y%m%d_%H%M%S).log

  '

 

  验收查看：

 

  screen -r pg_w6_release

  tail -n 160 logs/week6/week6_release_screen_*.log

  ls -lh release/

  find release/v1.0.0-aaai2027 -maxdepth 2 -type f | sort | head -n 80

 

  13. 可选：一键全流程执行命令

 

  如果服务器资源稳定、前置 W0 已完成，可以用项目自带总控脚本串行执行 W1-W6。注意这条命令不利于中途逐周把关；AAAI 2027

  Oral 级别论文更建议使用上面的分周命令。

 

  screen -S pg_all_6weeks -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

 

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

 

  {

    echo "===== ALL 6-WEEK EXPERIMENT START ====="

    date

    bash scripts/run_full_experiment.sh

    echo "===== ALL OUTPUT SUMMARY ====="

    find logs tables figures release -maxdepth 3 -type f | sort | tail -n 200

    echo "===== ALL 6-WEEK EXPERIMENT DONE ====="

    date

  } 2>&1 | tee -a logs/run_meta/run_full_experiment_screen_$(date +%Y%m%d_%H%M%S).log

  '

 

  14. 失败补跑与断点恢复命令

 

  这些脚本大多有“输出已存在则跳过”的逻辑，因此可直接重跑对应周脚本做断点恢复。

 

  # W1 补跑

  screen -S pg_w1_retry -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

  bash scripts/week1_main_matrix.sh 2>&1 | tee -a logs/week1/week1_retry_$(date +%Y%m%d_%H%M%S).log

  '

 

  # W2 补跑

  screen -S pg_w2_retry -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

  bash scripts/week2_ood_fpr.sh 2>&1 | tee -a logs/week2/week2_retry_$(date +%Y%m%d_%H%M%S).log

  '

 

  # W3 补跑

  screen -S pg_w3_retry -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

  bash scripts/week3_ablation.sh 2>&1 | tee -a logs/week3/week3_retry_$(date +%Y%m%d_%H%M%S).log

  '

 

  # W4 补跑

  screen -S pg_w4_retry -dm bash -lc '

  set -euo pipefail

  cd "$PROJECT_ROOT"

  source "$(conda info --base)/etc/profile.d/conda.sh"

  conda activate "${PGSEC_ENV:-pgsec}"

  export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

  bash scripts/week4_poison_latency.sh 2>&1 | tee -a logs/week4/week4_retry_$(date +%Y%m%d_%H%M%S).log

  '

 

  15. 实验完整性检查命令

 

  cd "$PROJECT_ROOT"

 

  # screen 会话状态

  screen -ls

 

  # 关键表格

  ls -lh \

    tables/week1_main_comparison.csv \

    tables/week2_ood_matrix.csv \

    tables/week2_fpr_progression.csv \

    tables/week3_theorem1_validation.csv \

    tables/week4_poison_matrix.csv \

    tables/week4_latency.csv \

    tables/week4_obfuscation.csv \

    tables/week5_early_block_precision.csv 2>/dev/null

 

  # 关键图

  ls -lh figures/week*.pdf 2>/dev/null

 

  # JSON 数量粗查

  echo "week1 json:" && find logs/week1 -maxdepth 1 -name "*.json" | wc -l

  echo "week2 json:" && find logs/week2 -maxdepth 1 -name "*.json" | wc -l

  echo "week3 theorem json:" && find logs/week3/theorem1 -maxdepth 1 -name "*.json" 2>/dev/null | wc -l

  echo "week4 poison json:" && find logs/week4/poison -maxdepth 1 -name "*.json" 2>/dev/null | wc -l

  echo "week4 latency json:" && find logs/week4/latency -maxdepth 1 -name "*.json" 2>/dev/null | wc -l

  echo "week4 obfuscation json:" && find logs/week4/obfuscation -maxdepth 1 -name "*.json" 2>/dev/null | wc -l

 

  # 检查 JSON 是否有明显空文件

  find logs -name "*.json" -size 0 -print

 

  # 保存最终实验证据包

  tar czf "logs/run_meta/final_experiment_artifacts_$(date +%Y%m%d_%H%M%S).tar.gz" \

    logs tables figures configs/environment.lock.yml configs/pip_freeze.txt paper release 2>/dev/null || true

 

  16. 论文撰写直接使用的核心产物清单

 

  # 主结果表，对应论文 Section 4.2

  tables/week1_main_comparison.csv

  figures/week1_main_comparison.pdf

 

  # OOD 与 FPR 工程，对应论文 Section 4.5 / 4.8

  tables/week2_ood_matrix.csv

  tables/week2_fpr_progression.csv

  figures/week2_fpr_engineering.pdf

 

  # 消融与理论验证，对应论文 Section 4.3 / 3.3.3

  tables/week3_ablation_lambda_v.csv

  tables/week3_ablation_epsilon.csv

  tables/week3_ablation_window_w.csv

  tables/week3_ablation_topk.csv

  tables/week3_ablation_monotone.csv

  tables/week3_ablation_extractor.csv

  tables/week3_ablation_memory_size.csv

  tables/week3_ablation_backbone.csv

  tables/week3_theorem1_validation.csv

 

  # 投毒、延迟、混淆鲁棒性，对应论文 Section 4.4 / 4.6 / 4.7

  tables/week4_poison_matrix.csv

  figures/week4_poison_robustness.pdf

  tables/week4_latency.csv

  figures/week4_latency_p50_p95_p99.pdf

  tables/week4_obfuscation.csv

 

  # Early-Block hop 对齐，对应论文 Section 4.9 / appendix

  tables/week5_early_block_precision.csv

 

  # 可复现发布包，对应 artifact appendix

  release/v1.0.0-aaai2027/

  release/precedentguard_v1.0.0-aaai2027.tar.gz

 

  17. 建议执行顺序

 

  # 1. 准备

  # 执行第 0 节

 

  # 2. 开监控

  # 执行第 2 节

 

  # 3. W0

  # 依次执行：

  # pg_w0_env

  # pg_w0_data

  # pg_w0_models

  # pg_w0_smoke 或 pg_w0_repro_quick

 

  # 4. 主实验

  # 依次执行：

  # pg_w1_main

  # pg_w2_ood_fpr

  # pg_w3_ablation

  # pg_w4_poison_latency

 

  # 5. 人工标注与论文证据归档

  # 准备 data_norm/agentharm_test_43_with_hop_gt.jsonl

  # 执行 pg_w5_paper

 

  # 6. 发布包

  # 执行 pg_w6_release

 

  # 7. 最终验收

  # 执行第 15 节完整性检查

 

  整体上，这套命令会把断线风险隔离到 screen 会话内，把每个阶段的标准输出和错误输出都落到 logs/，同时保留 tables/、

  figures/、configs/environment.lock.yml、configs/pip_freeze.txt、release/ 等论文撰写和复现实验需要的关键过程文件。对于

  AAAI 2027 Oral 级别目标，建议严格采用分周执行和验收，不建议直接跳到一键 run_full_experiment.sh，因为主表、OOD、消融、

  投毒和延迟每一类结果都需要单独检查失败 cell、NaN、空 JSON、异常 FPR/FNR 和模型降级情况。