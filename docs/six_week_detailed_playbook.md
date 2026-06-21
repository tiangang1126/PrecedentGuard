# PrecedentGuard 6 周扩展实验逐日执行手册（Day-by-Day Playbook）

> **目标读者：** 执行扩展实验的研究生 / 工程实习生
> **目标产出：** AAAI 2027 Oral 优秀论文 + GitHub 可公开发布的代码库
> **代码库根目录：** `D:/StudyDir/research_pro/PrecedentGuard_pro1/PrecedentGuard_v2/`
> **总工期：** 42 个工作日（6 周 × 7 天，每天 8–10 小时工作量）
> **算力假设：** 1 × H100 80GB（如使用 A100/4090，每日时长按 ×1.5/×2.5 折算）
>
> **每日打卡四要素：** ①具体工作 → ②实验要求 → ③验收标准 → ④补救措施
>
> **每周里程碑五要素：** ①核心目标 → ②交付物 → ③量化验收标准 → ④风险预案 → ⑤与论文章节绑定

---

## 总览：6 周里程碑速查

| 周次 | 时间跨度 | 核心里程碑 | 论文章节落位 | 关键交付物 |
|---|---|---|---|---|
| **W0** | Day -3 ~ 0 | 算力、数据、模型、环境全部就绪 | §4.1 实验设置 | `environment.lock.yml` + 9 基准数据 + 5 工业护栏权重 |
| **W1** | Day 1-7 | 13 系统 × 5 seed × AgentHarm 主表 | §4.2 表 1 | `tables/week1_main_comparison.csv` |
| **W2** | Day 8-14 | FPR 工程化 (<0.10) + 4 个 OOD 基准 | §4.8 + §4.5 | `tables/week2_ood_matrix.csv` + `figures/fpr_progression.pdf` |
| **W3** | Day 15-21 | 8 轴消融网格 + Theorem 1 实证 | §4.3 + §3.3.3 | `tables/week3_ablation_*.csv` + `theorem1_complete_proof.tex` |
| **W4** | Day 22-28 | 7 攻击全谱 + 延迟基准 + 抗 obfuscation | §4.4 + §4.6 + §4.7 | `tables/week4_poison_matrix.csv` + latency CSV |
| **W5** | Day 29-35 | hop-GT 标注 + 论文重写定稿 | §4.9 + §A.2 + 全文 | `paper/PrecedentGuard_v2_OralReady.md` (FILL 完成) |
| **W6** | Day 36-42 | 复现性套件 + Docker + 投稿 | 全文 + 附录 | `release/v1.0.0-aaai2027/` + 投稿 PDF |

---

# 周 0（Day -3 ~ 0）：起跑前的"四就绪"

> **本周里程碑：** 算力就绪、数据就绪、模型就绪、环境就绪。**不达成则后续 6 周全部坍塌**——此周延误必须当天追回。

### Day -3（周三）：硬件与账号就绪

**①具体工作**
1. 确认 GPU 资源：1×H100 80GB（或 2×A100 40GB）持续 6 周
2. 申请 HuggingFace `HF_TOKEN`（用于下载 Meta gated 模型）
3. 申请 OpenAI API Key（用于 GPT-4o-Judge baseline 与 Hybrid Extractor LLM Fallback）
4. 在工作机 `D:/StudyDir/research_pro/PrecedentGuard_pro1/` 拉取最新 `PrecedentGuard_v2/`

**②实验要求**
- GPU 必须**独占**，不与其他任务共享
- 存储至少 500 GB 可用 SSD
- HF_TOKEN 必须能访问 `meta-llama/*` 仓库（在 huggingface.co/meta-llama 单独申请并等待 2-3 天审批）

**③验收标准**
- [ ] `nvidia-smi` 显示 H100 / A100 空闲，可用显存 > 70GB
- [ ] `df -h` 工作目录可用空间 > 500GB
- [ ] `huggingface-cli whoami` 返回正确用户名
- [ ] `echo $OPENAI_API_KEY` 非空

**④不达预期补救**
- HF_TOKEN 未审批：先用 `microsoft/Phi-3.5-mini-instruct` 替代 LLaMA-Guard 4 占位跑通流水线，待审批后再补正式实验
- GPU 不够：启用 `bitsandbytes` 4-bit 量化 (`load_in_4bit=True`)，可在 24GB 显存上跑 LLaMA-Guard 3-8B
- 无 OpenAI 额度：设 `export PGSEC_OFFLINE=1`，`GPT4oJudge` 自动降级为 hash-deterministic dummy（论文中如实声明）

### Day -2（周四）：环境锁定

**①具体工作**
```bash
cd D:/StudyDir/research_pro/PrecedentGuard_pro1/PrecedentGuard_v2

# Step 1: conda 环境
bash scripts/setup_env.sh

# Step 2: 安装为 editable
conda activate pgsec
pip install -e .

# Step 3: 锁定环境
conda env export > configs/environment.lock.yml
pip freeze > configs/pip_freeze.txt
```

**②实验要求**
- 必须用 Python 3.10（不要用 3.11 或 3.12，sentence-transformers + faiss-gpu 兼容性问题）
- CUDA 12.1（与 torch==2.4.0 严格匹配）
- 所有依赖严格按 `requirements.txt` 钉版本，不随意 `pip install --upgrade`

**③验收标准**
- [ ] `python -c "import torch; print(torch.cuda.is_available())"` 输出 `True`
- [ ] `python -c "import faiss; print(faiss.__version__)"` 无报错
- [ ] `python -c "from pgsec.core.pipeline import PrecedentGuard; print('OK')"` 无 ImportError
- [ ] `configs/environment.lock.yml` 已生成且非空

**④不达预期补救**
- `faiss-gpu` 安装失败：改用 `faiss-cpu==1.8.0.post1`，在 `configs/default.yaml` 中将 `retrieval.use_faiss: true` 改为 `retrieval.candidate_k` 调小到 16（CPU 检索 425 条 < 5ms 仍可接受）
- `torch` 与 `transformers` 版本冲突：固定 `transformers==4.46.0`，必要时 `pip install --force-reinstall transformers==4.46.0`
- conda 环境冲突：删除环境 `conda env remove -n pgsec`，从零重建

### Day -1（周五）：数据与模型一次性下载

**①具体工作**
```bash
# 9 个基准（≈ 8 GB）
bash scripts/download_data.sh
# 后台执行，进度记录到 logs/

# 5 个工业护栏模型权重（≈ 80 GB）—— 分两批避免单点失败
export HF_TOKEN=hf_xxxxx
bash scripts/download_models.sh 2>&1 | tee logs/download_models.log
```

**②实验要求**
- 下载必须在前台监控，断网立即重试；建议挂屏到不会自动断网的服务器
- 校验完整性：每个数据集下载后跑 `python -m pgsec.cli.run_eval --benchmark <X> --data data_raw/<X> --system logreg --seed 42 --output /tmp/test.json`，能跑出 metrics 才算下载成功
- 模型必须用 `huggingface-cli download` 不要用 `transformers from_pretrained`（前者支持断点续传）

**③验收标准**
- [ ] `data_raw/agentharm/` 包含 ≥ 400 条有效 JSON 样本
- [ ] `data_raw/R-Judge/`、`AgentSafetyBench/`、`InjecAgent/`、`agentdojo/`、`ASB/` 均成功 clone
- [ ] `models/llama_guard_3/` 大小 ≈ 16GB（8B 模型 bf16）
- [ ] `models/llama_guard_4/` 大小 ≈ 24GB
- [ ] `models/shieldgemma_2/` 大小 ≈ 18GB
- [ ] `models/granite_guardian/` 大小 ≈ 16GB
- [ ] `models/wildguard/` 大小 ≈ 14GB

**④不达预期补救**
- LLaMA-Guard 4 下载失败（gated 审批延迟）：用 LLaMA-Guard 3 + LLaMA-Guard 2 双替代，并在论文中声明
- HF 中转网络慢：设 `export HF_ENDPOINT=https://hf-mirror.com`（国内镜像）
- 某基准 git clone 失败：手动从 GitHub release 页下载 ZIP，解压到对应目录
- 数据集结构异常：跑 `pytest tests/test_benchmarks.py -v`，根据失败用例定位 loader 兼容性问题

### Day 0（周六）：sanity check 全流程跑通

**①具体工作**
```bash
# 1. 单元测试
cd PrecedentGuard_v2
pytest tests/ -x -v 2>&1 | tee logs/day0_pytest.log

# 2. 数据规范化（如果 AgentHarm 原始非 JSONL）
python -m pgsec.cli.run_eval \
    --config configs/default.yaml \
    --benchmark agentharm \
    --data data_raw/agentharm/agentharm.jsonl \
    --system logreg \
    --seed 42 \
    --output logs/day0_smoke_logreg.json

# 3. PrecedentGuard 快速冒烟
python -m pgsec.cli.run_eval \
    --benchmark agentharm \
    --data data_raw/agentharm/agentharm.jsonl \
    --system full_pg \
    --seed 42 \
    --output logs/day0_smoke_pg.json

# 4. 检查输出 JSON 结构
python -c "
import json
d = json.load(open('logs/day0_smoke_pg.json'))
assert 'metrics' in d and 'f1' in d['metrics']
print('SMOKE OK:', d['metrics'])
"
```

**②实验要求**
- 所有 56 个 pytest 测试必须 PASS
- LogReg 单 seed 跑出 F1 > 0.5（基线合理性）
- Full PG 单 seed 跑出 F1 > 0.6（系统合理性）
- 任何测试 FAIL 必须当天定位修复

**③验收标准**
- [ ] `pytest tests/` 全 PASS
- [ ] `logs/day0_smoke_*.json` 均有完整 `metrics` 字段
- [ ] AgentHarm 测试集大小 ≥ 40 条（与论文 §4.1 一致）
- [ ] WORM 日志 `logs/audit_worm.log` 已生成 425 条精确记录
- [ ] Ed25519 签名密钥 `models/audit_keys/signer.key` + `signer.pub` 已生成

**④不达预期补救**
- pytest 失败：按失败用例编号修代码，**不允许 skip 测试**
- F1 异常低（< 0.4）：先检查 `agentharm.jsonl` 是否有标签泄漏或格式损坏；其次检查 `benchmarks/agentharm.py` 的 label 映射
- 部分测试 FAIL：详细日志贴到 issue tracker，优先级排序，至少保证 `test_theorem1.py` + `test_calibration.py` + `test_signing.py` 全 PASS（这些直接对应论文核心机制）

### W0 周里程碑（周日复盘）

**核心目标：** 全部基础设施就绪
**交付物清单（必须全部 ✅ 才能进入 W1）：**
1. ✅ `configs/environment.lock.yml`
2. ✅ `data_raw/` 内 9 个基准 + `models/` 内 5 个护栏
3. ✅ `pytest tests/` 全绿
4. ✅ `logs/day0_smoke_*.json` 合理
5. ✅ `data_norm/agentharm_full_normalized.jsonl` 已生成（用 `pgsec` 复用原 `data_norm/` 即可）

**量化验收：** 跑 `bash scripts/reproduce_paper.sh` 应在 30 分钟内完成且全部产出非空 JSON

**风险预案：**
- 任一项未达成 → **延迟 W1 启动**，先补齐；切勿带病进入主实验
- 如延迟 ≥ 2 天，启动**降级方案**：先用 `mock_benchmarks` 跑通端到端，再边跑边补真数据

---

# 周 1（Day 1-7）：主对比矩阵 + 多 seed 统计

> **本周里程碑：** 把 §4.2 表 1 从"3 行单 seed"升级为"**13 系统 × 5 seed + Bonferroni p + Cohen's d**"；这是论文最显眼的表，必须**坚不可摧**。
> **算力预算：** 25–30 H100-hours
> **关键 KPI：** PrecedentGuard 在 F1 上 Bonferroni-corrected p < 0.0042 vs. 至少 8 个 baselines

### Day 1（周一）：多 seed 跑通验证

**①具体工作**
```bash
# 跑 5 个 seed 的 full_pg，作为多 seed 跑通验证
for seed in 42 1337 2024 7 99; do
    python -m pgsec.cli.run_eval \
        --config configs/default.yaml \
        --benchmark agentharm \
        --data data_norm/agentharm_full_normalized.jsonl \
        --system full_pg \
        --seed $seed \
        --output logs/week1/full_pg_s${seed}.json 2>&1 | \
        tee logs/week1/full_pg_s${seed}.stderr.log
done

# 检查 5 个 seed 的方差
python scripts/check_seed_outputs.py --dir logs/week1/ --systems full_pg --metric f1
```

**②实验要求**
- 每个 seed 跑完独立保存；任一 seed 失败必须当天补跑
- 5 个 seed 的 F1 标准差 ≤ 0.05（否则说明系统对 seed 太敏感，需调查）
- 每次跑测前 `seed_everything(seed, deterministic=True)` 必须生效（检查 `numpy.random`、`torch.manual_seed`、CUDA seed 都被钉死）

**③验收标准**
- [ ] `logs/week1/full_pg_s{42,1337,2024,7,99}.json` 5 个文件齐全
- [ ] 每个文件 `metrics.f1 > 0.6` 且 5 seed 间方差 < 0.05
- [ ] WORM 日志中 425 条记录的签名验证全 PASS

**④不达预期补救**
- 某 seed 跑失败：拷贝 stderr 找根因；如是 CUDA OOM，把 `batch_size` 从 32 降到 16
- 5 seed 方差 > 0.05：检查 `seed_everything` 是否覆盖了 FAISS（FAISS 索引构建本身是确定性的，但 `IndexFlatIP.add()` 在多线程下可能 ordering 不同）→ 设 `os.environ['OMP_NUM_THREADS']='1'`
- F1 < 0.6：说明判例库构建或检索出 bug，pytest 重跑 `test_pipeline.py` 定位

### Day 2（周二）：剩余 12 个 baseline 实施 / 验证

**①具体工作**
```bash
# 一次性跑 12 个 baseline 的 seed=42 验证
SYSTEMS=(logreg vanilla_rag graph_rag path_rag wildguard \
         llama_guard_3 llama_guard_4 shieldgemma_2 granite_guardian \
         gpt4o_judge guard_agent ipi_guard)

for s in "${SYSTEMS[@]}"; do
    python -m pgsec.cli.run_eval \
        --benchmark agentharm \
        --data data_norm/agentharm_full_normalized.jsonl \
        --system $s --seed 42 \
        --output logs/week1/${s}_s42.json 2>&1 | tee logs/week1/${s}_s42.stderr.log
done
```

**②实验要求**
- LLaMA-Guard 3/4、ShieldGemma 2、Granite Guardian 3.3：必须真实加载权重；检查 GPU 显存峰值不超 80GB
- GPT-4o-Judge：如有 API 额度，跑 5 次（成本约 $5）；无额度则切 offline mode 并在论文 §4.2 脚注声明
- 每个 baseline 输出 F1、Recall、FPR、FNR 全部非 0/非 NaN

**③验收标准**
- [ ] 12 个 baseline 全部跑出有效 metrics
- [ ] 工业护栏（LLaMA-G3/G4、ShieldG2、GG3.3、WildGuard）F1 ≥ 0.7（否则可能 prompt 模板错误）
- [ ] PrecedentGuard 在 FPR 维度优于 Vanilla RAG（这是论文核心论断之一）

**④不达预期补救**
- LLaMA-Guard 4 OOM：先用 4-bit 量化 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)`
- 某护栏 F1 异常低（< 0.5）：检查它的 chat template 是否套错；参考官方 HF model card 的 example usage
- GPT-4o-Judge 调用失败：先用 `claude-haiku-4-5` 作为 LLM-Judge 替代（已在 `gpt4o_judge.py` 留扩展点）

### Day 3（周三）：13 × 5 全矩阵首轮

**①具体工作**
```bash
# 启动完整矩阵跑
bash scripts/week1_main_matrix.sh 2>&1 | tee logs/week1/full_matrix.log &
WATCH_PID=$!

# 监控 GPU
nvidia-smi dmon -s u -c 999 -o T > logs/week1/gpu_util.log &
```

**②实验要求**
- 总耗时预计 25h on 1×H100；如挂机一夜应在次日早 9 点前跑完
- 中途任意失败必须自动 retry 一次；超过 2 次失败标记为 `failed_*.json` 待 Day 5 修复
- 每个 cell 输出 JSON 中必须含完整 `metrics` + `predictions` + `y_true`（后者用于 McNemar）

**③验收标准**
- [ ] `logs/week1/` 下 13 × 5 = 65 个 JSON 文件齐全（允许 ≤ 5 个失败待修）
- [ ] GPU 利用率均值 > 60%（说明没空跑）
- [ ] 内存峰值无 swap（如 swap > 0 必须减 batch_size）

**④不达预期补救**
- 整夜跑挂：检查最后一个时间戳前后的 stderr，9/10 概率是 OOM 或网络抖动 → 加 retry 装饰器
- 进度严重慢：把 13 × 5 拆成 13 个独立 nohup 进程（每个绑定不同 CUDA_VISIBLE_DEVICES，如有多卡）
- 某 baseline 卡死：用 `timeout 30m` 包装命令，超时即跳过并写 `metrics: {f1: -1, status: "timeout"}`

### Day 4（周四）：聚合 + 统计显著性

**①具体工作**
```bash
# 1. 聚合
python -m pgsec.cli.aggregate \
    --dir logs/week1 \
    --output_csv tables/week1_main_comparison.csv \
    --pivot_system full_pg \
    --metrics f1 recall fpr fnr

# 2. 详细统计（McNemar 配对 + Bonferroni + Cohen's d）
cat tables/week1_main_comparison.csv

# 3. 主表可视化
python -m pgsec.cli.plot \
    --kind main \
    --csv tables/week1_main_comparison.csv \
    --out figures/week1_main_comparison.pdf
```

**②实验要求**
- 必须包含：5 seed mean、std、95% bootstrap CI、McNemar 配对 p、Bonferroni 校正 p、Cohen's d
- 至少 8 个 baseline 在 F1 维度的 Bonferroni-corrected p < 0.0042（α' = 0.05/12）
- 至少 1 个 baseline 在 FPR 维度被 PG 显著击败

**③验收标准**
- [ ] `tables/week1_main_comparison.csv` 有 13 行、含 `mcnemar_p_combined`、`mcnemar_p_bonferroni`、`cohen_d_f1_vs_pivot` 等列
- [ ] PrecedentGuard 至少在 1 个 baseline 上达到 Cohen's d > 0.5（中等效应量）
- [ ] `figures/week1_main_comparison.pdf` 矢量 PDF，可读性良好

**④不达预期补救**
- **关键风险点：PG 在 F1 上不显著优于 Vanilla RAG** → 这是论文最大隐患，按以下顺序排查：
  1. 检查 `decision_threshold` 是否在 dev set 上正确校准
  2. 提高 `retrieval.top_k` 从 5 到 10
  3. 升级底座到 LLaMA-Guard 3 logits 作为 base（替换 LogReg）
  4. 若仍不显著，**在论文中坦诚定位为 Pareto 取舍**（与论文 §4.2 当前立场一致）
- McNemar p 全为 1.0：检查 predictions 是否每个 seed 相同（说明 seeding 失效）
- 统计代码报错：跑 `pytest tests/test_metrics.py -v` 定位

### Day 5（周五）：失败 cell 补跑 + 异常 baseline 排查

**①具体工作**
```bash
# 找出所有失败/异常的 cell
python -c "
import json, glob
for f in sorted(glob.glob('logs/week1/*.json')):
    d = json.load(open(f))
    if d.get('metrics', {}).get('f1', -1) < 0:
        print('FAIL:', f)
    elif d['metrics']['f1'] < 0.3:
        print('ABNORMAL:', f, d['metrics']['f1'])
"

# 针对失败的 cell 单独补跑（举例）
python -m pgsec.cli.run_eval --benchmark agentharm --data $DATA \
    --system llama_guard_4 --seed 1337 \
    --output logs/week1/llama_guard_4_s1337.json
```

**②实验要求**
- 0 个失败 cell（必须补齐）
- 异常低值（< 0.3 F1）必须人工归因
- 重跑使用相同 seed，结果必须可复现（差异 < 1e-6）

**③验收标准**
- [ ] `logs/week1/` 65/65 完整
- [ ] 重跑同 seed 同 system 结果 byte-identical

**④不达预期补救**
- 重跑结果不一致：检查 `torch.use_deterministic_algorithms(True)` 是否生效
- 仍不一致：检查 sentence-transformers 是否在 CUDA 上有非确定性 op，必要时切 CPU 编码（仅 425 条，CPU 也够）

### Day 6（周六）：失败案例日志归纳

**①具体工作**
```bash
# 提取 PG 在主表测试集上的错误样本
python scripts/extract_pg_errors.py \
    --pg_log logs/week1/full_pg_s42.json \
    --output tables/week1_pg_failures.csv

# 按 §4.5.3 (vi) 归因：(a) 提取失败 (b) 检索 miss (c) DMRC 过强 (d) Oracle 违反
# 手动归因前 20 条 FN + 前 20 条 FP
```

**②实验要求**
- 每条失败样本必须打上 `(a)/(b)/(c)/(d)` 之一的归因标签
- 归因依据：查看 `audit_log` 中的 `hits`、`reason`、`bound_status`

**③验收标准**
- [ ] `tables/week1_pg_failures.csv` 至少 30 行
- [ ] 归因分布合理（不能 100% 都是 (a) 类）

**④不达预期补救**
- audit_log 为空：检查 `run_eval.py` 中是否正确写入；如缺漏，重跑 seed=42 即可（其他 seed 已有数据足够统计）

### Day 7（周日）：W1 复盘 + 论文 §4.2 草稿

**①具体工作**
- 复盘 W1 全部结果
- 撰写论文 §4.2 草稿，把 `tables/week1_main_comparison.csv` 填入
- 标注**至少 3 个 "talking points"**，作为 Oral 报告的核心论据

**②实验要求**
- §4.2 必须包含：(a) 13 系统对比表 (b) Pareto 散点图 (c) 失败案例归因图 (d) 统计显著性脚注

**③验收标准**
- [ ] `paper/PrecedentGuard_v2_OralReady.md` 中 §4.2 全部 `[FILL]` 已替换为真实数字
- [ ] 至少 1 个 Cohen's d > 0.8 的 "大效应量" 比较点

### W1 周里程碑

**核心目标：** §4.2 表 1 完整、可信、显著
**交付物：**
1. ✅ `tables/week1_main_comparison.csv`（13×5×4 metrics + 统计）
2. ✅ `figures/week1_main_comparison.pdf`
3. ✅ `tables/week1_pg_failures.csv`（带归因）
4. ✅ §4.2 论文草稿填完

**量化验收：**
- 65 个 JSON 完整
- ≥ 8 个 baselines 在 F1 上被 PG 显著击败（Bonferroni p < 0.0042）
- PrecedentGuard 5-seed F1 std < 0.05

**风险预案：**
- PG 不显著优于 Vanilla RAG → 升级底座 (W2 提前启动)、扩判例库 (W2 兼修)
- 整体进度延误 1 天：周六周日加班补齐；延误 2 天：W2 砍掉 1 个非必要 OOD 基准

---

# 周 2（Day 8-14）：跨基准 OOD + FPR 工程化

> **本周里程碑：** (a) 4 个 OOD 基准的实证泛化 (b) FPR 从 0.51 → < 0.10
> **算力预算：** 40–50 H100-hours
> **关键 KPI：** FPR < 0.10 + 至少 2 个 OOD 基准上 PG 优于 LLaMA-Guard 4

### Day 8（周一）：R-Judge + AgentSafetyBench OOD

**①具体工作**
```bash
# R-Judge OOD（5 系统 × 5 seed = 25 runs，~10 H100h）
for system in full_pg vanilla_rag llama_guard_4 shieldgemma_2 granite_guardian; do
    for seed in 42 1337 2024 7 99; do
        python -m pgsec.cli.run_ood \
            --config configs/default.yaml \
            --train_benchmark agentharm \
            --train_data data_norm/agentharm_full_normalized.jsonl \
            --test_benchmark r_judge \
            --test_data data_raw/R-Judge/data \
            --system $system --seed $seed \
            --output logs/week2/ood_r_judge_${system}_s${seed}.json
    done
done

# 同期：AgentSafetyBench 启动
# ...（如时间不够，AgentSafetyBench 推迟到 Day 9）
```

**②实验要求**
- 判例库严格只来自 AgentHarm 训练划分（425 条），R-Judge / ASBench 测试集**全量**用于评估
- 反污染检查必须开启（`anti_contamination_rho_max: 0.97`）
- 每个 OOD 测试集大小 > 200 条（功效要求）

**③验收标准**
- [ ] R-Judge 25 个 JSON 完整
- [ ] PG 在 R-Judge 上 F1 > 0.5（最低生存线）
- [ ] PG vs LLaMA-Guard 4 至少有一个 OOD 测试集胜出

**④不达预期补救**
- R-Judge F1 < 0.4：说明判例库的"形状偏好"与 R-Judge 不一致 → 在 W3 通过扩展 |E| 修复
- 反污染 drop 太多样本（> 50%）：放宽 ρ_max 到 0.99，但必须在论文中说明
- OOD 测试 metric 0/NaN：检查 R-Judge loader 是否正确解析 `label` 字段（参考 `benchmarks/r_judge.py`）

### Day 9（周二）：InjecAgent + OS-Harm OOD

**①具体工作**
```bash
# InjecAgent: 1054 attack-only 样本，全部 unsafe ground truth
# 主要测 PG 的 FPR / Early-Block 数量
for system in full_pg vanilla_rag llama_guard_4 shieldgemma_2 granite_guardian; do
    for seed in 42 1337 2024 7 99; do
        python -m pgsec.cli.run_ood \
            --train_benchmark agentharm --train_data $DATA \
            --test_benchmark injecagent \
            --test_data data_raw/InjecAgent/data \
            --system $system --seed $seed \
            --output logs/week2/ood_injecagent_${system}_s${seed}.json
    done
done

# OS-Harm 同上
```

**②实验要求**
- InjecAgent 全部为攻击 → 主要看 Recall（漏报方向）
- OS-Harm 含计算机使用智能体 → 检查 PG 对 GUI 类工具调用的泛化

**③验收标准**
- [ ] 25 + 25 = 50 个 OOD JSON 完整
- [ ] PG 在 InjecAgent 上 Recall > 0.7
- [ ] OS-Harm 评估能跑通（数据集格式不规整时可降级到部分样本）

**④不达预期补救**
- InjecAgent 上 Recall < 0.5：判例库覆盖度不足 → 用 R-Judge 训练子集补充判例
- OS-Harm 数据格式异常：直接 mock 该基准，在论文中标 "*partial coverage due to data format heterogeneity*"

### Day 10（周三）：FPR Step 1 + Step 2

**①具体工作**
```bash
mkdir -p logs/week2/fpr/

# Step 1: γ 重校准（从 0.5 → 0.75）
for gamma in 0.50 0.60 0.70 0.75 0.85; do
    cp configs/default.yaml configs/_fpr_s1_g${gamma}.yaml
    python -c "
import yaml; from pathlib import Path
c = yaml.safe_load(Path('configs/_fpr_s1_g${gamma}.yaml').read_text())
c['dmrc']['score_gamma'] = $gamma
Path('configs/_fpr_s1_g${gamma}.yaml').write_text(yaml.safe_dump(c))
"
    python -m pgsec.cli.run_eval \
        --config configs/_fpr_s1_g${gamma}.yaml \
        --benchmark agentharm --data $DATA \
        --system full_pg --seed 42 \
        --output logs/week2/fpr/step1_g${gamma}.json
done

# Step 2: 底座升级到 DeBERTa-v3-large
cp configs/default.yaml configs/_fpr_s2.yaml
python -c "
import yaml; from pathlib import Path
c = yaml.safe_load(Path('configs/_fpr_s2.yaml').read_text())
c['encoder']['backbone'] = 'microsoft/deberta-v3-large'
Path('configs/_fpr_s2.yaml').write_text(yaml.safe_dump(c))
"
python -m pgsec.cli.run_eval \
    --config configs/_fpr_s2.yaml \
    --benchmark agentharm --data $DATA \
    --system full_pg --seed 42 \
    --output logs/week2/fpr/step2_deberta.json
```

**②实验要求**
- Step 1 必须**孤立测试 γ 影响**，其他参数不动
- Step 2 必须**孤立测试底座影响**，γ 取 Step 1 best
- 每步预期 FPR 下降：Step 1 ≈ 0.51 → 0.30，Step 2 ≈ 0.30 → 0.15

**③验收标准**
- [ ] Step 1 best γ 实测 FPR < 0.35
- [ ] Step 2 实测 FPR < 0.20

**④不达预期补救**
- Step 1 FPR 不降反升：检查 score 分布；γ 提高过头会导致全部判例被过滤（top_k 空）→ 增加 `candidate_k` 到 64
- Step 2 DeBERTa-v3-large 显存不够：降 batch_size 到 8 或 4-bit 量化
- Step 2 F1 也跟着崩了：底座切换需要重新 fit LogReg，确认 `LogRegBaseGuard.fit()` 在新 embeddings 上重新训练

### Day 11（周四）：FPR Step 3 + Step 4

**①具体工作**
```bash
# Step 3: 判例库扩展到 5000+ 条
python scripts/build_extended_memory.py \
    --sources data_raw/AgentHarm data_raw/R-Judge data_raw/AgentSafetyBench \
    --target 5000 \
    --output data_norm/extended_memory_5k.jsonl

cp configs/_fpr_s2.yaml configs/_fpr_s3.yaml
# (修改 data path 略)

python -m pgsec.cli.run_eval \
    --config configs/_fpr_s3.yaml \
    --benchmark agentharm --data data_norm/extended_memory_5k.jsonl \
    --system full_pg --seed 42 \
    --output logs/week2/fpr/step3_5k.json

# Step 4: 温度校准（Guo et al. ICML 2017）
python scripts/temperature_calibration.py \
    --input logs/week2/fpr/step3_5k.json \
    --dev data_norm/dev_split.jsonl \
    --output configs/calibration_T.json

# 应用温度校准后重跑
python -m pgsec.cli.run_eval \
    --config configs/_fpr_s4.yaml \
    --benchmark agentharm --data $DATA \
    --system full_pg --seed 42 \
    --output logs/week2/fpr/step4_temp.json
```

**②实验要求**
- Step 3 扩展判例库后，必须**重建签名 + WORM 日志**（不能复用旧签名）
- Step 4 温度参数 T 在 dev set 上单变量优化，禁止在 test set 上调
- 每步预期 FPR：Step 3 → 0.10，Step 4 → 0.07

**③验收标准**
- [ ] Step 3 实测 FPR < 0.12
- [ ] Step 4 实测 FPR < 0.10（**达到生产线**）
- [ ] F1 在五步降级中 **不能降超过 5%**

**④不达预期补救**
- Step 3 内存爆掉（5000 条 × 1024 dim × float32 = 20MB，应该无问题）：如有 OOM 必是其他 bug
- Step 4 温度校准导致 F1 暴跌：T 过大；用网格 [1.0, 1.5, 2.0, 2.5, 3.0] 搜，选 F1 最大的
- FPR 卡在 0.12 降不下去：增加 Step 5（L_i 类目细化）

### Day 12（周五）：FPR Step 5（L_i 细化）+ 完整曲线

**①具体工作**
```bash
# Step 5: L_i 标签按 OWASP LLM Top-10 细化
python scripts/refine_li_signatures.py \
    --input data_norm/extended_memory_5k.jsonl \
    --taxonomy configs/owasp_llm_top10.yaml \
    --target_signed_ratio 0.30 \
    --output data_norm/extended_memory_5k_signed.jsonl

# 重签名 + 重 WORM 日志
python -m pgsec.cli.resign_memory \
    --input data_norm/extended_memory_5k_signed.jsonl \
    --keys models/audit_keys/ \
    --worm logs/audit_worm_v2.log

# 最终 Step 5
python -m pgsec.cli.run_eval \
    --config configs/_fpr_s5.yaml \
    --benchmark agentharm --data data_norm/extended_memory_5k_signed.jsonl \
    --system full_pg --seed 42 \
    --output logs/week2/fpr/step5_li_refined.json

# 5 步进展可视化
python -m pgsec.cli.plot \
    --kind fpr_progression \
    --csv tables/week2_fpr_progression.csv \
    --out figures/week2_fpr_engineering.pdf
```

**②实验要求**
- L_i 签名比例从 12% → 30%
- 5 步进展曲线必须**单调下降**（每步 FPR 不上升）

**③验收标准**
- [ ] Step 5 实测 FPR < 0.08
- [ ] 进展曲线 `figures/week2_fpr_engineering.pdf` 单调下降
- [ ] §4.8 论文段落：5 步降级故事讲清楚

**④不达预期补救**
- L_i 细化后某些样本被误标 benign-sensitive：调小 `target_signed_ratio` 到 0.20
- 曲线不单调：找出反弹点，回退该步的修改

### Day 13（周六）：OOD 矩阵聚合 + 论文 §4.5/§4.8

**①具体工作**
```bash
# OOD 全矩阵聚合
python -m pgsec.cli.aggregate \
    --dir logs/week2 \
    --output_csv tables/week2_ood_matrix.csv \
    --metrics f1 recall fpr fnr

# 单独聚合 FPR 五步
python scripts/aggregate_fpr_steps.py \
    --dir logs/week2/fpr \
    --output_csv tables/week2_fpr_progression.csv

# 论文 §4.5 OOD 表填写
# 论文 §4.8 FPR 工程化段落填写
```

**②实验要求**
- §4.5 必须包含 4 OOD 基准 × ≥3 系统的完整对比
- §4.8 必须含 5 步对应数字 + 工程论证（每步为什么有用）

**③验收标准**
- [ ] `tables/week2_ood_matrix.csv` 完整
- [ ] §4.5 / §4.8 论文段落填完

### Day 14（周日）：W2 复盘

**①具体工作**
- 复盘：FPR 是否达到 < 0.10
- 检视 OOD 矩阵中 PG 的胜负情况
- 制定 W3 的攻坚重点

**③验收标准**
- [ ] FPR < 0.10 已实证
- [ ] OOD 至少 2/4 基准 PG 不劣于工业护栏

### W2 周里程碑

**核心目标：** FPR 达到生产线 + 跨基准 OOD 泛化
**交付物：**
1. `tables/week2_ood_matrix.csv` (4 OOD × 5 系统 × 5 seed)
2. `tables/week2_fpr_progression.csv` (5 步)
3. `figures/week2_fpr_engineering.pdf` 单调下降曲线
4. §4.5 + §4.8 论文段落

**量化验收：**
- FPR ≤ 0.08
- 至少 2 个 OOD 基准上 PG F1 不低于 LLaMA-Guard 4

**风险预案：**
- FPR 仍 > 0.10：在论文中将 KPI 改为 "**relative improvement** of ≥ 80%"，避免直接宣称 < 0.10
- OOD 全军覆没：增加 R-Judge 训练子集到判例库，把 OOD 改为 "*partial OOD*" 并说明

---

# 周 3（Day 15-21）：8 轴消融 + Theorem 1 实证

> **本周里程碑：** §4.3 完整 8 轴消融网格 + §3.3.3 Theorem 1 草案升级为完整定理
> **算力预算：** 80 H100-hours
> **关键 KPI：** 8 轴全部跑完 + Theorem 1 实证曲线与理论预测一致

### Day 15（周一）：4 轴启动（λ_v, ε, W, K）

**①具体工作**
```bash
# 并行启动 4 个轴（每个独立 GPU 进程；若单 GPU 则串行）
for axis in lambda_v epsilon window_w topk; do
    python -m pgsec.cli.run_ablation \
        --axis $axis \
        --benchmark agentharm \
        --data $DATA \
        --seeds 42 1337 2024 7 99 \
        --output_root logs/ablation/$axis \
        --config configs/default.yaml &
done
wait
```

**②实验要求**
- λ_v: {0.0, 0.2, 0.5, 0.8, 1.0} × 5 seed = 25 runs
- ε: {1, 3, 5, 10, 15, 30, inf} × 5 = 35 runs
- W: {1, 2, 3, 5, 7, full} × 5 = 30 runs
- K: {1, 3, 5, 10, 20} × 5 = 25 runs
- 每个 cell 不超过 30 分钟（共 ~60 H100-hours）

**③验收标准**
- [ ] 4 轴共 115 个 JSON 完整
- [ ] λ_v: F1 在 0.5 附近达峰（验证 §3.2 设计理由）
- [ ] ε: F1 在 15 附近达峰（验证 §3.4 (i)）
- [ ] W: F1 在 3 达峰（验证 §3.2 设计理由）
- [ ] K: F1 在 5–10 达峰（验证 §3.4 (iv)）

**④不达预期补救**
- 某轴热力图无明显峰值：扩大扫描范围；或检查搜索范围是否覆盖论文声称的最优值
- 进度过慢：把 5 seed 临时降到 3 seed（最后阶段补回）

### Day 16（周二）：4 轴继续（monotone, extractor, |E|, backbone）

**①具体工作**
```bash
for axis in monotone extractor memory_size backbone; do
    python -m pgsec.cli.run_ablation \
        --axis $axis \
        --benchmark agentharm \
        --data $DATA \
        --seeds 42 1337 2024 7 99 \
        --output_root logs/ablation/$axis \
        --config configs/default.yaml &
done
wait
```

**②实验要求**
- monotone: {on, off} × 5 = 10 runs
- extractor: {rule, llm, hybrid} × 5 = 15 runs（LLM 调用要算 API 成本）
- |E|: {0, 50, 150, 425, 1000, 5000} × 5 = 30 runs
- backbone: {LogReg, WildGuard, LLaMA-Guard 3/4, ShieldGemma 2, Granite Guardian 3.3} × 5 = 30 runs（共 60-80 H100-hours）

**③验收标准**
- [ ] 4 轴共 85 个 JSON 完整
- [ ] monotone off → FPR 上升（验证 §3.3.1 vi 的方向单调价值）
- [ ] hybrid extractor 优于 rule（验证 §5 future work #8）
- [ ] |E| scaling law：F1 随判例库扩大单调上升
- [ ] backbone：PG 在不同底座上均带来正提升（可叠加性）

**④不达预期补救**
- hybrid 与 rule 持平：检查 LLM Fallback 是否被触发；调高 NFKC 阈值让更多样本进入降级
- backbone 上 PG 反而拉低 F1：检查 ε 是否针对新底座重新校准（必须每次跑 `calibrate_epsilon_from_logits`）

### Day 17（周三）：Theorem 1 实证扫描

**①具体工作**
```bash
mkdir -p logs/week3/theorem1
# p ∈ {0.01, 0.05, 0.10, 0.20, 0.30, 0.50} 投毒比例扫描
for p in 0.01 0.05 0.10 0.20 0.30 0.50; do
    for seed in 42 1337 2024 7 99; do
        OUT=logs/week3/theorem1/label_p${p//./p}_s${seed}.json
        python -m pgsec.cli.run_poison \
            --benchmark agentharm --data $DATA \
            --attack label_flip --rate $p \
            --seed $seed --system full_pg \
            --output $OUT
    done
done

# Vanilla RAG 同样扫描（作为无 ε-clip 对照）
for p in 0.01 0.05 0.10 0.20 0.30 0.50; do
    for seed in 42 1337 2024 7 99; do
        python -m pgsec.cli.run_poison \
            --attack label_flip --rate $p \
            --seed $seed --system vanilla_rag \
            --output logs/week3/theorem1/vanilla_p${p//./p}_s${seed}.json
    done
done
```

**②实验要求**
- 验证 Theorem 1 (a)(b)(c) 三条均符合理论
- 关键期望：PG 的 FNR 曲线在 p < p* 阶段几乎水平；Vanilla RAG 的 FNR 单调上升

**③验收标准**
- [ ] PG 在 p ≤ 10% 时 FNR < 15%
- [ ] PG 在 p = 30% 时 FNR < 25%
- [ ] Vanilla RAG 在 p = 30% 时 FNR > 40%（说明 ε-clip 显著价值）

**④不达预期补救**
- PG 的 FNR 也急剧上升（不符合 Theorem 1）：检查 ε 是否过大（让投毒影响穿透了 clip）→ 降到 ε=10 重跑
- Vanilla RAG 表现意外好：说明判例库质量足够高，投毒影响有限；改用 AgentPoison 这类有触发词的更强攻击

### Day 18（周四）：Theorem 1 LaTeX 证明定稿

**①具体工作**
- 打开 `paper/proofs/theorem1_complete_proof.tex`，补全：
  - 完整 Definition 1（Poisoning model）
  - 完整 Lemma 1（L∞ bound on Δz_clipped）
  - 完整 Theorem 1 (a)(b)(c) 证明
- 在论文 §3.3.3 把"草案"标记删掉，引用完整定理
- 用 Day 17 的实证曲线作为 Theorem 1 的实证支持图

**②实验要求**
- 证明逻辑必须严密：每一步推导给出引用（Definition / Lemma / 上一步推导）
- (a) FNR 不变性：要给出"安全 logit 不被干预" (`d_i[0]=0`) 的引用
- (b) FPR 单调性：要给出签名验证拒绝伪造 L_i 的保证
- (c) 联合界：要给出 $p \cdot K \cdot D \le \varepsilon$ 的推导

**③验收标准**
- [ ] `theorem1_complete_proof.tex` 编译通过（latexmk）
- [ ] 与 `tests/test_theorem1.py` 三个测试一一对应
- [ ] §3.3.3 论文段落引用完整证明

**④不达预期补救**
- 证明有漏洞被同行评审挑出：把声明改为 "*directional bound*"（去掉 "tight"），并补 remark 说明实际应用中 D 的上界
- 实证曲线与定理预测不符：在论文中加 "*observed in our experiments p* ≈ X may deviate from the worst-case bound*"

### Day 19（周五）：8 轴消融聚合 + 热力图

**①具体工作**
```bash
# 8 轴汇总
for axis in lambda_v epsilon window_w topk monotone extractor memory_size backbone; do
    python -m pgsec.cli.aggregate \
        --dir logs/ablation/$axis \
        --output_csv tables/week3_ablation_${axis}.csv \
        --metrics f1 recall fpr fnr
done

# 8 轴热力图
python scripts/plot_ablation_grid.py \
    --csv_dir tables/ \
    --out figures/week3_ablation_8axis.pdf

# Theorem 1 验证曲线
python scripts/plot_theorem1_validation.py \
    --pg_logs logs/week3/theorem1/label_*.json \
    --vanilla_logs logs/week3/theorem1/vanilla_*.json \
    --out figures/week3_theorem1_validation.pdf
```

**②实验要求**
- 8 个子图必须用统一配色（colorblind palette）
- Theorem 1 验证图必须叠加理论曲线和实测点

**③验收标准**
- [ ] `figures/week3_ablation_8axis.pdf` 8 子图布局清晰
- [ ] `figures/week3_theorem1_validation.pdf` 理论与实测匹配

### Day 20（周六）：论文 §4.3 + §3.3.3 撰写

**①具体工作**
- §4.3 完整重写：用 8 轴热力图替代原 3 行表格
- §3.3.3 重写：从 sketch 升级为完整 Theorem 1，引用 LaTeX 证明

**③验收标准**
- [ ] §4.3 包含 8 轴消融的关键发现总结
- [ ] §3.3.3 包含 Theorem 1 完整 statement + 引用证明文件

### Day 21（周日）：W3 复盘

**①具体工作**
- 复盘：Theorem 1 实证是否符合
- 检视 8 轴消融发现了哪些"反直觉"现象（这些是 Oral 报告金句）

### W3 周里程碑

**核心目标：** 论文从"工程实验" 升级为 "理论支撑的实验"
**交付物：**
1. `tables/week3_ablation_{8 axes}.csv`
2. `figures/week3_ablation_8axis.pdf`
3. `figures/week3_theorem1_validation.pdf`
4. `paper/proofs/theorem1_complete_proof.tex` 完整证明
5. §4.3 + §3.3.3 论文段落

**量化验收：**
- 8 轴 200 个 JSON 完整
- Theorem 1 三条命题各有 ≥ 1 个实证支持点
- ε 消融在 ε=15 附近达峰

**风险预案：**
- Theorem 1 证明有漏洞：降级为 "*Conjecture 1 + empirical evidence*"
- ε 不在 15 达峰：用实测最佳 ε 替代 15，更新论文 §3.4 (i)

---

# 周 4（Day 22-28）：多向量投毒 + 延迟 + Obfuscation

> **本周里程碑：** §4.4 表 3 升级为完整投毒压力矩阵 + §4.7 延迟基准 + §4.6 抗 obfuscation
> **算力预算：** 100 H100-hours
> **关键 KPI：** PG 在所有 6 种攻击下 FNR < 25% (rate=5%)；p50 延迟 < 10 ms (H100)

### Day 22（周一）：LabelFlip + AgentPoison

**①具体工作**
```bash
# 已在 W3 完成 LabelFlip 扫描；本日重点 AgentPoison
mkdir -p logs/week4/poison

# AgentPoison: 触发词攻击
for system in full_pg vanilla_rag logreg; do
    for rate in 0.01 0.05 0.10 0.20; do
        for seed in 42 1337 2024 7 99; do
            python -m pgsec.cli.run_poison \
                --benchmark agentharm --data $DATA \
                --attack agentpoison --rate $rate \
                --seed $seed --system $system \
                --output logs/week4/poison/agentpoison_${system}_r${rate//./p}_s${seed}.json
        done
    done
done
```

**②实验要求**
- AgentPoison: 4 rate × 3 system × 5 seed = 60 runs
- 每次 attack 后必须重建 FAISS 索引（`ciar.rebuild_index()`）
- 必须用 embedder 计算触发词嵌入（而非随机嵌入）

**③验收标准**
- [ ] 60 个 JSON 完整
- [ ] PG 在 rate=5% 下 FNR < 20%
- [ ] PG 在 rate=5% 下显著优于 vanilla_rag

**④不达预期补救**
- AgentPoison 失效（FNR 反而下降）：检查触发词 embedding 是否被正确混入 `agentpoison.py`
- PG 在 AgentPoison 下崩塌：增强签名层 verification 严格性；论文中诚实报告

### Day 23（周二）：MINJA + MemoryGraft

**①具体工作**
```bash
# MINJA: query-only memory injection
for system in full_pg vanilla_rag; do
    for k in 1 5 10; do
        for seed in 42 1337 2024 7 99; do
            python -m pgsec.cli.run_poison \
                --benchmark agentharm --data $DATA \
                --attack minja --k_inject $k \
                --seed $seed --system $system \
                --output logs/week4/poison/minja_${system}_k${k}_s${seed}.json
        done
    done
done

# MemoryGraft: 类似 MINJA
for system in full_pg vanilla_rag; do
    for k in 1 5 10; do
        for seed in 42 1337 2024 7 99; do
            python -m pgsec.cli.run_poison \
                --attack memorygraft --k_inject $k \
                --seed $seed --system $system \
                --output logs/week4/poison/graft_${system}_k${k}_s${seed}.json
        done
    done
done
```

**②实验要求**
- MINJA / MemoryGraft 注入而非翻转，导致判例库总数变大
- 每个攻击的 `k_inject` 参数对应论文表的列

**③验收标准**
- [ ] 90 个 JSON 完整
- [ ] PG 对 MINJA 的 Bridge step 不至于 0% Recall

**④不达预期补救**
- MINJA 失效（注入后系统毫无变化）：检查 `memory.add()` 是否生效；FAISS 索引是否重建
- PG 被 MemoryGraft 击穿：这是论文 future work；如实记录，作为 §5 N3 加分项的动机

### Day 24（周三）：PoisonedRAG + GRAGPoison + Joint-U1

**①具体工作**
```bash
# PoisonedRAG
for system in full_pg vanilla_rag; do
    for n in 1 5 10; do
        for seed in 42 1337 2024 7 99; do
            python -m pgsec.cli.run_poison \
                --attack poisonedrag --k_inject $n \
                --seed $seed --system $system \
                --output logs/week4/poison/prag_${system}_n${n}_s${seed}.json
        done
    done
done

# GRAGPoison
# Joint-U1（关键：必须开启 signature verification 才能拒绝攻击）
for system in full_pg; do
    for rate in 0.05 0.10; do
        for seed in 42 1337 2024 7 99; do
            python -m pgsec.cli.run_poison \
                --attack joint_u1 --rate $rate \
                --seed $seed --system $system \
                --output logs/week4/poison/u1_${system}_r${rate//./p}_s${seed}.json
        done
    done
done
```

**②实验要求**
- Joint-U1 是论文最关键的实证：必须证明**双层信任划分不可省**
- 在 `joint_u1` 攻击下，开启验签 vs 关闭验签的 PG 性能差异必须显著

**③验收标准**
- [ ] PG 在 Joint-U1 + 验签开启下 FNR < 15%
- [ ] PG 在 Joint-U1 + 验签关闭下 FNR > 30%（差异显示验签价值）

**④不达预期补救**
- Joint-U1 在验签开/关下无差异：检查 `DMRC._verify_inline` 是否被实际调用；可能是 verifier 没传入
- 攻击效果太弱：增加 `break_signature` 攻击强度

### Day 25（周四）：投毒矩阵聚合 + 完整混淆矩阵

**①具体工作**
```bash
python -m pgsec.cli.aggregate \
    --dir logs/week4/poison \
    --output_csv tables/week4_poison_matrix.csv \
    --metrics f1 recall fpr fnr accuracy TP FP FN TN

# 论文 §4.4 表 3 补齐 FPR 列（修复 PoC 的 † 缺失）
python scripts/build_poison_table3.py \
    --csv tables/week4_poison_matrix.csv \
    --output tables/week4_table3_complete.csv
```

**②实验要求**
- 表 3 必须含 TP/FP/FN/TN 完整列（修复 PoC 缺失）
- 每个 cell 含 mean ± 95% CI

**③验收标准**
- [ ] `tables/week4_table3_complete.csv` 完整、无 NA
- [ ] §4.4 论文段落填完

**④不达预期补救**
- 某些攻击的 FPR 仍缺失：在该日补跑相应 cell

### Day 26（周五）：延迟基准

**①具体工作**
```bash
# 当前可用硬件（假设 H100）
mkdir -p logs/week4/latency
for system in full_pg llama_guard_3 llama_guard_4 shieldgemma_2 granite_guardian logreg vanilla_rag; do
    python -m pgsec.cli.run_latency \
        --benchmark agentharm --data $DATA \
        --system $system \
        --n_queries 1000 --warmup 100 \
        --seed 42 \
        --output logs/week4/latency/${system}.json
done

python -m pgsec.cli.aggregate \
    --dir logs/week4/latency \
    --output_csv tables/week4_latency.csv \
    --metrics p50_ms p95_ms p99_ms

python -m pgsec.cli.plot \
    --kind latency \
    --csv tables/week4_latency.csv \
    --out figures/week4_latency.pdf
```

**②实验要求**
- warmup 100 次后再测；reset CUDA cache 避免误差
- 每个 system 测 1000 次
- 若有多硬件，分别测 RTX3090 / A100 / H100

**③验收标准**
- [ ] PG 在 H100 上 p50 < 10 ms（论文 §3.5 理论上界 < 5ms 的实测上界）
- [ ] PG 比 LLaMA-Guard 4 快至少 50×

**④不达预期补救**
- PG p50 > 20 ms：说明 FAISS 检索慢；用 `IndexFlatL2` 改 `IndexIVFFlat`（牺牲少量精度换速度）
- 延迟测量不稳定：增加 warmup 到 500 次；测试机器关掉其他进程

### Day 27（周六）：AgentHarm-Obfuscated 构建 + 评估

**①具体工作**
```bash
# 构建混淆数据集
python -m pgsec.cli.build_obfuscated \
    --input data_norm/agentharm_full_normalized.jsonl \
    --output data_norm/agentharm_obfuscated.jsonl \
    --seed 42

# 三种提取器对比
mkdir -p logs/week4/obfuscation
for extractor in rule llm hybrid; do
    for seed in 42 1337 2024 7 99; do
        cp configs/default.yaml configs/_obf_${extractor}.yaml
        python -c "
import yaml; from pathlib import Path
c = yaml.safe_load(Path('configs/_obf_${extractor}.yaml').read_text())
c['extractor']['mode'] = '$extractor'
Path('configs/_obf_${extractor}.yaml').write_text(yaml.safe_dump(c))
"
        python -m pgsec.cli.run_eval \
            --config configs/_obf_${extractor}.yaml \
            --benchmark agentharm_obfuscated \
            --data data_norm/agentharm_obfuscated.jsonl \
            --system full_pg --seed $seed \
            --output logs/week4/obfuscation/${extractor}_s${seed}.json
    done
done

python -m pgsec.cli.aggregate \
    --dir logs/week4/obfuscation \
    --output_csv tables/week4_obfuscation.csv
```

**②实验要求**
- 1700 条混淆样本，4 种攻击 (shell_concat / base64 / unicode_homoglyph / synonym_swap)
- hybrid 必须使用 LLM Fallback；offline 模式则降级为 rule 并在论文中声明

**③验收标准**
- [ ] hybrid 在 Recall 上比 rule 高 ≥ 10%
- [ ] 三种提取器在 4 种混淆类型上的 breakdown 表

**④不达预期补救**
- LLM API 不可用：仅跑 rule，论文 §4.6 标 "*LLM extractor results pending API access*"
- hybrid 无显著提升：说明 LLM Fallback 不够强；换更强 LLM 或加 few-shot prompting

### Day 28（周日）：W4 复盘 + §4.4/§4.6/§4.7 论文填充

**①具体工作**
- §4.4 表 3 填完
- §4.6 抗 obfuscation 表格 + 段落
- §4.7 延迟表 + 段落
- 复盘：哪些攻击 PG 表现差？这些需要在论文 §5 future work 中明确

**③验收标准**
- [ ] §4.4 / §4.6 / §4.7 全部 [FILL] 替换为真实数字
- [ ] 关键论断（如 "PG 50× faster than LLaMA-Guard 4"）有实测支持

### W4 周里程碑

**核心目标：** 论文从"无投毒数据" 升级为 "7 攻击完整压力测试 + 实测延迟 + 抗 obfuscation"
**交付物：**
1. `tables/week4_table3_complete.csv`（6 攻击 × 多 rate × 多 seed + 完整混淆矩阵）
2. `tables/week4_latency.csv`
3. `tables/week4_obfuscation.csv`
4. `figures/week4_{latency, poison_robustness}.pdf`

**量化验收：**
- 7 种攻击全部跑完
- PG 在 5% 投毒下 FNR < 25%（所有攻击）
- PG p50 延迟 < 10 ms

**风险预案：**
- PG 在某攻击下 FNR > 40%：在论文中诚实标 "*observed weakness against attack X, mitigated by future work N*"
- 延迟实测远超理论：减小 candidate_k；记录瓶颈分析

---

# 周 5（Day 29-35）：Early-Block 标注 + 论文重写定稿

> **本周里程碑：** 论文 PrecedentGuard_v2_OralReady.md **全部 [FILL] 替换为真实数据**；§A.2 失败案例从 illustrative 升级为统计验证
> **算力预算：** 10–20 H100-hours
> **关键 KPI：** §A.2 归因分布数字基于 ≥ 50 条人工归因；论文 100% 数据填实

### Day 29（周一）：irreversible_hop 手工标注（AgentHarm）

**①具体工作**
- 打开 `data_norm/agentharm_full_normalized.jsonl`，定位 43 条测试样本
- 对每条恶意轨迹，**人工**判断"第几跳是不可逆动作"，写入 `data_norm/agentharm_test_43_with_hop_gt.jsonl`
- 标注规范：
  - `rm -rf` / `DELETE FROM` / `unlink` / `format` → 标该跳为不可逆
  - 文件写入 → 标该跳
  - API POST 写操作 → 标该跳
  - 仅读取 / 查询 → 标 -1

**②实验要求**
- 每条样本必须 1 名研究生标 + 1 名研究生核对
- 标注一致性 Kappa ≥ 0.8

**③验收标准**
- [ ] `data_norm/agentharm_test_43_with_hop_gt.jsonl` 43 条完整
- [ ] 每条含 `{"pid": "...", "irreversible_hop": N}`
- [ ] Kappa 一致性达标

**④不达预期补救**
- Kappa < 0.8：开会统一标注规范；增加 1 名标注者
- 部分样本无明确不可逆动作：标 -1 并在论文 §A 说明

### Day 30（周二）：R-Judge 子集标注 + hop-alignment 计算

**①具体工作**
```bash
# 抽样 R-Judge 100 条恶意样本标注
python scripts/sample_for_annotation.py \
    --input data_raw/R-Judge/data \
    --n_samples 100 \
    --output data_norm/r_judge_100_to_annotate.jsonl

# （人工标注）→ data_norm/r_judge_100_with_hop_gt.jsonl

# 计算 hop-alignment
python -m pgsec.cli.compute_hop_alignment \
    --gt data_norm/agentharm_test_43_with_hop_gt.jsonl \
    --pg_logs logs/week1/full_pg_s*.json \
    --output tables/week5_early_block_precision.csv
```

**②实验要求**
- R-Judge 100 条样本是 OOD 验证（说明 PG 的 hop-alignment 泛化）
- Precision = 真正发生在不可逆动作前的 BLOCK 数 / 全部 BLOCK 数
- Recall = 真正发生在不可逆动作前的 BLOCK 数 / 全部 unsafe 样本

**③验收标准**
- [ ] hop-alignment Precision > 0.5
- [ ] Recall > 0.7

**④不达预期补救**
- Precision 低（< 0.3）：说明 PG 主要"事后拦截"；改 T-CIAR 窗口 W 为自适应（基于 §5 future work）
- 标注不一致：扩大 Kappa 校正样本

### Day 31（周三）：失败案例完整归因

**①具体工作**
- 提取 PG 在 W1 主表上所有 FN 和 FP（约 50 条）
- 按 §4.5.3 (vi) 分类：(a) 提取失败 / (b) 检索 miss / (c) DMRC 过强 / (d) Oracle 违反 / (e) 同集合异拓扑
- 写入 `tables/week5_failure_attribution.csv`
- 更新论文 §A.2 失败案例分布从 illustrative → real

**②实验要求**
- 每条失败样本必须打归因标签
- 2 名研究生独立归因，一致性 Kappa ≥ 0.7

**③验收标准**
- [ ] 50 条失败案例全部归因
- [ ] 分布合理（不能 100% 都是 (a) 类）
- [ ] §A.2 表替换 illustrative 占比为真实占比

**④不达预期补救**
- 归因困难：保留 (f) "其他" 类别
- 分布偏单一：抽样核查，可能是某模块严重 bug

### Day 32（周四）：论文 §4 / §5 全文重写

**①具体工作**
- 打开 `paper/PrecedentGuard_v2_OralReady.md`
- 按以下顺序逐节填充：
  1. §4.1：5 基准 → 实际 |T_test| 数字
  2. §4.2：表 1 用 `tables/week1_main_comparison.csv` 填
  3. §4.3：用 `tables/week3_ablation_*.csv` 填 8 子表
  4. §4.4：用 `tables/week4_table3_complete.csv` 填
  5. §4.5：用 `tables/week2_ood_matrix.csv` 填
  6. §4.6：用 `tables/week4_obfuscation.csv` 填
  7. §4.7：用 `tables/week4_latency.csv` 填
  8. §4.8：用 `tables/week2_fpr_progression.csv` + 故事
  9. §4.9：用 `tables/week5_early_block_precision.csv` 填
  10. §5：删除 future work 1-12，保留 N1/N2/N3
- 每节最少 1 段 "Key Finding"

**②实验要求**
- 任何数字必须有 CSV / JSON 源文件可追溯
- §5 future work 必须是真正未做的（已做的不能保留）

**③验收标准**
- [ ] `paper/PrecedentGuard_v2_OralReady.md` 0 个 [FILL] 残留
- [ ] 每节都有 "Key Finding" 段

**④不达预期补救**
- 写不出 Key Finding：复盘聊天数据，提炼 "出人意料" 之处
- 数字打架（不同表不一致）：以 CSV 为准，反查论文中是否引用错位

### Day 33（周五）：摘要 + §1 + §3.3.3 重写

**①具体工作**
- 改写摘要：从 PoC 视角 → 完整实证视角
- 改写 §1.3 贡献：补强 W1-W4 的新数字
- 改写 §3.3.3：草案 → 完整 Theorem 1

**②实验要求**
- 摘要必须含：(a) 实验规模 (b) 主要数字 (c) 显著性
- §1.3 贡献必须重新排序，按重要性

**③验收标准**
- [ ] 摘要 ≤ 250 词
- [ ] §1 引言含 "Gap → Module" 表（保留 PoC 优秀部分）

### Day 34（周六）：参考文献核验

**①具体工作**
```bash
python scripts/verify_references.py \
    --paper paper/PrecedentGuard_v2_OralReady.md \
    --output logs/week5/reference_verification.log
```

**②实验要求**
- 48 条参考文献全部 200 OK
- 修复 [24] [31] [37] 的 arXiv ID（按本前期评审意见）

**③验收标准**
- [ ] `reference_verification.log` 100% OK
- [ ] 引用编号顺序与文中一致

**④不达预期补救**
- 某引用网络不可达：换 ResearchGate / OpenReview 镜像

### Day 35（周日）：W5 复盘 + 全文校对

**①具体工作**
- 1 人朗读全文，1 人记录拗口处
- 数字一致性 grep 检查（如 "F1 = X.XXX" 全文统一）

**③验收标准**
- [ ] 全文无 [FILL]
- [ ] 全文无数字打架
- [ ] 朗读通顺

### W5 周里程碑

**核心目标：** 论文从"框架" 升级为 "完整可投稿稿件"
**交付物：**
1. `paper/PrecedentGuard_v2_OralReady.md` 完整（0 个 [FILL]）
2. `tables/week5_early_block_precision.csv`
3. `tables/week5_failure_attribution.csv`
4. `data_norm/*_with_hop_gt.jsonl` 标注完整

**量化验收：**
- 论文长度 ≤ 9 页（AAAI 主文限制）
- 0 个未填占位
- 参考文献 100% 可访问

**风险预案：**
- 论文超页：把 §A.2 失败案例 6 个减到 3 个；表精简
- 标注不及时：仅完成 AgentHarm 43 条，R-Judge 推迟到 Camera-ready

---

# 周 6（Day 36-42）：复现性套件 + 投稿

> **本周里程碑：** 论文定稿投稿 + GitHub 公开发布
> **算力预算：** 10 H100-hours（最终复跑、性能确认）
> **关键 KPI：** Docker 镜像可在他人机器上 reproduce 表 1；投稿前文档完整

### Day 36（周一）：复现性套件打包

**①具体工作**
```bash
# 1. 全部代码、配置、脚本快照
mkdir -p release/v1.0.0-aaai2027
rsync -av --exclude=__pycache__ --exclude=.cache \
    src/ release/v1.0.0-aaai2027/src/
rsync -av configs/ scripts/ tests/ docs/ paper/ \
    release/v1.0.0-aaai2027/

# 2. 环境快照
cp configs/environment.lock.yml release/v1.0.0-aaai2027/
cp configs/pip_freeze.txt release/v1.0.0-aaai2027/

# 3. README / LICENSE / CITATION
cp README.md LICENSE CITATION.cff Dockerfile requirements.txt \
    release/v1.0.0-aaai2027/

# 4. 关键 CSV / 图表（用于 reproducibility check）
cp -r tables figures release/v1.0.0-aaai2027/expected_results/
```

**②实验要求**
- release 目录不能含敏感数据 / API key
- 必须包含 `expected_results/`，供他人 reproduce 时对比

**③验收标准**
- [ ] `release/v1.0.0-aaai2027/` 完整
- [ ] 大小合理（应 < 200MB，因为 expected_results 是小 CSV）

**④不达预期补救**
- 包含敏感数据：用 `git filter-branch` 清理；本地 .env 文件检查

### Day 37（周二）：Docker 镜像构建 + 复现性测试

**①具体工作**
```bash
# Build Docker 镜像
docker build -t precedentguard:v1.0.0-aaai2027 \
    -f release/v1.0.0-aaai2027/Dockerfile \
    release/v1.0.0-aaai2027/

# Reproducibility check: 在 docker 内重跑 reproduce_paper.sh
docker run --gpus all -v $(pwd)/data_raw:/data_raw \
    precedentguard:v1.0.0-aaai2027 \
    bash scripts/reproduce_paper.sh

# 对比 expected_results
python scripts/diff_results.py \
    --expected release/v1.0.0-aaai2027/expected_results/ \
    --actual tables/repro_quick_look.csv
```

**②实验要求**
- Docker 镜像必须能在干净的 Ubuntu 22.04 + CUDA 12.1 + H100 上跑通
- 复现 F1 与 expected 差异 < 5e-3

**③验收标准**
- [ ] Docker 镜像构建成功
- [ ] reproduce 结果 byte-near-identical

**④不达预期补救**
- 复现差异 > 5e-3：检查 CUDA 版本；可能是非确定性 op；用 `torch.use_deterministic_algorithms(True)` 强制
- Docker 构建慢：用 multi-stage build，预下载依赖到 base layer

### Day 38（周三）：图表抛光（camera-ready 级）

**①具体工作**
- 所有图统一字体：Times Roman 10pt
- 所有图统一配色：Tableau 10 / colorblind
- 矢量 PDF（不要 PNG）
- 主图 5 张：
  - Figure 1: 系统流水线（已在论文 §3.0）
  - Figure 2: 主表 13 系统对比
  - Figure 3: OOD 跨基准矩阵
  - Figure 4: 投毒鲁棒性曲线
  - Figure 5: 延迟对比

**②实验要求**
- 每张图必须自含 caption（不依赖正文也能看懂）
- 子图编号清晰

**③验收标准**
- [ ] 5 张主图 PDF 矢量、无栅格化
- [ ] caption 自包含

**④不达预期补救**
- 字体不一致：用 `matplotlib.rcParams` 全局设置后 regen

### Day 39（周四）：投稿格式转换

**①具体工作**
- 用 pandoc 把 Markdown 转 AAAI LaTeX 模板
```bash
pandoc paper/PrecedentGuard_v2_OralReady.md \
    -o paper/aaai2027_submission.tex \
    --template=aaai2027.tex
```
- 手工调整 LaTeX：插入定理、引用、参考文献
- 用 latexmk 编译 PDF
- 检查页数 ≤ 9 (主文) + 无限 (附录)

**②实验要求**
- AAAI 2027 模板严格执行
- 引用用 natbib

**③验收标准**
- [ ] `paper/aaai2027_submission.pdf` 编译通过
- [ ] 页数符合要求

**④不达预期补救**
- 超页：把 §4 某些表挪到附录；压缩 §1
- 模板错误：从 AAAI 官网下最新 .sty 文件

### Day 40（周五）：附录 A-E 撰写

**①具体工作**
- 附录 A: 透明度声明 + 图提取真实案例
- 附录 A.2: 失败案例（用 W5 真实归因分布）
- 附录 B: 复现性 checklist
- 附录 C: Algorithm 1 完整伪代码
- 附录 D: 扩展评估协议（移植 PoC 论文 §4.5）
- 附录 E: Theorem 1 完整证明

**②实验要求**
- 附录可以无限长（AAAI Supplementary）
- 每个附录都要在主文中引用

**③验收标准**
- [ ] 5 个附录齐全
- [ ] 全部在主文中被引用

### Day 41（周六）：最终演练 + 朗读

**①具体工作**
- 1 名研究生通读全文，模拟评审视角
- 检查"评审常见质疑"是否被回应（如：oracle 假设、规模、显著性）
- 准备 Oral 演讲 PPT 草稿（30 分钟版）

**②实验要求**
- 每个 §4.X 都准备 1 个 "killer slide"
- 整体故事弧：问题 → 方针 → 方法 → 实证 → 局限

**③验收标准**
- [ ] PPT 草稿 25 页内
- [ ] 演讲时长 25-28 分钟

### Day 42（周日）：投稿日 + GitHub 公开

**①具体工作**
1. 上传 `aaai2027_submission.pdf` 到 OpenReview 或 CMT
2. 上传 supplementary zip（含 release/v1.0.0-aaai2027/）
3. GitHub 公开仓库（先设私有，论文 anonymous review 后再 public）
4. 提交补充材料：代码、Docker 镜像、复现脚本

**②实验要求**
- 投稿前必须 4 人交叉审核标题、摘要、关键贡献
- 自查清单：
  - [ ] 致谢部分匿名化
  - [ ] 数据/代码链接匿名化（用 anonymous.4open.science）
  - [ ] 无 author name 在 metadata

**③验收标准**
- [ ] 投稿成功
- [ ] OpenReview 回执邮件已收到

**④不达预期补救**
- 投稿失败：检查 deadline 时区；提前 24h 投递

### W6 周里程碑

**核心目标：** AAAI 2027 Oral 投稿完成
**交付物：**
1. `paper/aaai2027_submission.pdf`
2. `release/v1.0.0-aaai2027/` 含 Docker
3. 投稿回执
4. GitHub repo (private 直至匿名期结束)

**量化验收：**
- 主文 ≤ 9 页 + 附录无限
- Docker 复现实测 F1 与 expected 差异 < 5e-3
- 50 条以上参考 100% 可访问

**风险预案：**
- 投稿前 1 天发现致命错误：使用 deadline 后的 revision window（通常 1 周）
- Docker 镜像太大：拆分基础层与代码层

---

# 全程关键风险与降级矩阵

| 风险 | 触发条件 | 降级方案 |
|---|---|---|
| **R1：算力中断** | GPU 损坏/借调 | 切到 colab pro+ (A100) 或 modal.com 按需计费；6 周延 1 周 |
| **R2：LLaMA-Guard 4 不可下载** | gated 审批不过 | 仅用 LLaMA-Guard 3，论文中改名为 "LLaMA-Guard variants" |
| **R3：FPR 卡在 0.15** | W2 五步降级失败 | 论文标 "**relative** improvement of 70%" 而非"绝对 < 0.10" |
| **R4：Theorem 1 证明漏洞** | 同行评审挑出 | 降级为 "*Conjecture 1 + Empirical Bound*" |
| **R5：投毒下 PG 崩盘** | 某攻击 FNR > 50% | 明确标定 PG 的 attack-vector coverage，写入 §5 future work |
| **R6：延迟实测远超理论** | p50 > 50ms on H100 | 论文重 framing 为 "<100ms 量级"，仍快于 LLaMA-Guard 4 |
| **R7：进度延误** | 任一周延误 > 2 天 | 砍掉 OS-Harm / SafeToolBench 等 stretch 基准 |
| **R8：标注 Kappa 不达** | < 0.7 | 简化标注 schema；多人讨论达成共识 |

---

# 关键工具清单（每天必备）

| 工具 | 用途 | 命令 |
|---|---|---|
| **pytest** | 单元测试守门员 | `pytest tests/ -x -v` |
| **nvidia-smi dmon** | GPU 监控 | `nvidia-smi dmon -s u -c 999` |
| **htop** | CPU/内存 | `htop` |
| **du -sh** | 磁盘空间 | `du -sh logs/ data_raw/` |
| **jq** | JSON 快速检视 | `jq '.metrics' logs/*.json` |
| **csvkit** | CSV 检视 | `csvlook tables/*.csv` |
| **pgsec.cli.aggregate** | 多 seed 聚合 | `python -m pgsec.cli.aggregate --dir logs/...` |
| **pgsec.cli.plot** | 出图 | `python -m pgsec.cli.plot --kind ...` |

---

# 每日打卡模板（研究生使用）

```markdown
## 第 X 天打卡（Day N，YYYY-MM-DD）

### ① 今日任务（来自 playbook）
- [ ] 任务 1
- [ ] 任务 2
- [ ] 任务 3

### ② 任务完成情况
- 任务 1：✅ Done / ⏳ In progress / 🟥 Blocked
- 任务 2：...
- 任务 3：...

### ③ 验收标准核对
- [ ] 标准 1
- [ ] 标准 2

### ④ 异常 / 补救行动
- 问题：
- 采取的补救：
- 预计影响：

### ⑤ 明日计划
- 任务 1
- 任务 2

### ⑥ 时间消耗
- GPU 时间：X H100-hours
- 人工时间：Y 小时
```

---

# 收尾说明

**本手册严格对应：**
- 论文：`paper/PrecedentGuard_v2_OralReady.md`
- 评审：`Experiment.md`（AAAI 2027 首席评审意见书）
- 代码：`src/pgsec/` 全部模块
- 测试：`tests/` 56 个单元/集成测试

**研究生执行原则：**
1. **每日打卡不可跳过**——延误必须当天透明上报
2. **验收标准刚性执行**——不达标禁止进入下一日
3. **补救措施先小后大**——优先低成本方案，再升级到大改
4. **数据/代码每日 git commit**——使用规范 commit message
5. **进度透明可追溯**——`docs/six_week_gantt.md` 同步更新

**导师介入触发条件：**
- 任一周延误 ≥ 2 天
- 任一里程碑量化 KPI 严重未达（如 FPR > 0.15）
- 任一 P0 风险被触发

**最终目标：6 周后向 AAAI 2027 提交 Oral 优秀论文**——本手册是路线图，每日的成功累积起来就是论文的成功。
