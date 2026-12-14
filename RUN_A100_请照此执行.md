# A100 运行指令：精度矩阵 + 能效矩阵

本页保留 2026-07-28 的历史实验入口。IEEE IoT-J 修回的四长度扫描、续跑与 CIM 注意力统计见 [README_修回实验.md](README_修回实验.md)。

生成日期：2026-07-28（v4）。本文档覆盖论文表 II（精度消融）、下游任务
与表 IV（数据通路能效对比）所需的全部数据。

## 0. 本版新增

| 新增内容 | 说明 |
|---|---|
| `simulator/absmx_simulator/datapaths.py` | 四个数据通路预设：`absmx` / `a-mx` / `b-mx` / `cambricon-cim` |
| `simulator/absmx_simulator/downstream.py` | 零样本多选题评估（HellaSwag、Mobile-MMLU） |
| `scripts/current/run_accuracy_matrix.py` | 精度矩阵：模型 × 数据集 × 6 档消融 |
| `scripts/current/run_energy_matrix.py` | 能效矩阵：4 数据通路 × 6 模型 |
| Qwen3 负载模型 | `qwen3-4b/8b/32b`，含 SwiGLU 三矩阵 FFN（gate/up 合并计为双倍 repetitions） |
| CLI `downstream` 子命令 + `--datapath` / `--model` 参数 | 见下文 |

数据通路参数（用户提供，2026-07-28）：

| 通路 | 宏能量/次 32×16 MVM | clk/4-bit digit | 准入 |
|---|---:|---:|---|
| absMX | 37 450 fJ | 12 | 有 |
| a-MX | 90 365 fJ | 12 | 无 |
| b-MX | 196 800 fJ | 2 | 无 |
| Cambricon-CIM | 62 804 fJ（机制推导） | 12 | 无 |

**Cambricon-CIM 是机制推导值，非实测**：以 a-MX 为基底，设编码基改造
消除 80% 的模拟转换（转换占宏能量 45%），并在剩余部分增加 10% 编码开销。
交叉验证：由此得到的 absMX/Cambricon ≈ 1.47×，与原稿报告的 1.40× 吻合。
若能取得直接可比的实测值，请替换 `datapaths.py` 中的三个常量。

单元测试 26/26 通过。

## 1. 环境与资产

```bash
cd <解压目录>/absMX_evaluation_review_bundle_20260723
python -m pip install -r requirements_review.txt
export PYTHONPATH=$PWD/simulator
```

需要自备（**本包不含模型与数据集**）：

- 六个模型快照：`opt-125m`、`opt-350m`、`opt-1.3b`、`qwen3-4b`、`qwen3-8b`、`qwen3-32b`
  建议统一放在 `<MODEL_ROOT>/<模型名>` 下，脚本按此约定拼路径；
  个别模型路径不同可用 `--model-path qwen3-8b=/其它/路径` 覆盖。
- 文本文件（JSON，形如 `{"texts": [...]}` 或直接是字符串列表）：
  - WikiText-2 上下文长度 1024 的窗口（可用本包 `opt350m_wikitext2_budget_sweep.py` 生成）
  - LAMBADA 同格式
- 下游任务文件（JSON/JSONL）：
  - HellaSwag：字段 `ctx` / `endings` / `label`
  - Mobile-MMLU：字段 `question` / `choices` / `answer`（answer 支持 0-based 索引或 A/B/C/D）

**重要**：`qwen3-*` 的 hidden/ffn/layers 取自公开配置，跑之前请用快照里的
`config.json` 核对一次（尤其 `qwen3-4b` 的 `intermediate_size`），不一致会
让能效数字偏移。

## 2. 精度矩阵（表 II）

六档消融：`ideal_bf16`、`ideal_mxint8`、`efac_only`、`sc_only`、
`macro_only`（ADC+MBS）、`all_errors`。

```bash
python scripts/current/run_accuracy_matrix.py \
  --model-root <MODEL_ROOT> \
  --wikitext <WIKITEXT_JSON> \
  --lambada  <LAMBADA_JSON> \
  --context-length 1024 \
  --max-samples 8 \
  --device cuda \
  --continue-on-error
```

产出 `results/accuracy_matrix/`：
- `accuracy_matrix.csv`（**每跑完一格就重写一次，可随时中断查看**）
- `<模型>/<数据集>/<消融档>.json`（完整结果，含 ADC 统计与调度统计）

说明：
- `ideal_bf16` 档同时输出 FP 基线（`run_baseline=true`），其余档只跑 absMX 路径；
- 显存不足时加 `--vector-chunk 32`（或 16），只影响速度不影响数值；
- 只想补跑某几档：`--ablations efac_only all_errors`；
- 只想跑某几个模型：`--models opt-350m qwen3-8b`。

## 3. 下游任务（HellaSwag / Mobile-MMLU）

对每个模型分别跑（下游脚本一次只处理一个模型）：

```bash
python -m absmx_simulator.cli downstream \
  --config configs/review_candidates/opt350m_wikitext2_group32_accuracy.yaml \
  --model-dir <MODEL_ROOT>/opt-350m \
  --model opt-350m \
  --task hellaswag=<HELLASWAG_JSONL> \
  --task mobile_mmlu=<MOBILE_MMLU_JSONL> \
  --max-items 1000 \
  --device cuda \
  --output-dir results/downstream/opt-350m
```

输出 `downstream_accuracy.json`，含每个任务的 `accuracy`（求和 log-likelihood）
与 `accuracy_length_normalized`（长度归一化，HellaSwag 的常规口径），以及
baseline 对照与差值。

## 4. 能效矩阵（表 IV）

```bash
# 先确保有 absMX 的准入轨迹（若尚无，见 RUN_EPSILON_SWEEP_请照此执行.md 步骤 A）
python scripts/current/run_energy_matrix.py \
  --trace traces/opt350m_wikitext2_group32_budget_2m6_trace.csv \
  --seq-len 1024 --generated-tokens 128
```

产出 `results/energy_matrix/`：
- `energy_matrix.csv`：24 行（6 模型 × 4 通路），含 prefill/decode/整体
  TOPS/W、能量、时延、面积、跳过率
- `energy_matrix_relative.csv`：每个模型下 absMX 相对其余三者的倍数
- `<模型>/<通路>.json`：逐负载明细

注意：`--trace` 只作用于 absMX；三个基线无准入机制，预设会自动清空轨迹。
省略 `--trace` 则 absMX 也按无准入运行，可作为"关闭准入"的对照点。

单个组合也可直接跑：

```bash
python -m absmx_simulator.cli analytic \
  --config configs/review_candidates/opt350m_wikitext2_group32_power.yaml \
  --datapath a-mx --model qwen3-8b \
  --output-dir results/single_check
```

## 5. 回传清单

1. `results/accuracy_matrix/accuracy_matrix.csv` + 各 JSON
2. `results/downstream/*/downstream_accuracy.json`
3. `results/energy_matrix/energy_matrix.csv` 与 `energy_matrix_relative.csv`
4. 若跑了 ε 扫描：`traces/opt350m_wikitext2_group32_budget_sweep.csv`
5. 运行日志中的 `[fail]` / `[skip]` 行

## 6. 故障排除

- **PPL 数量级异常（>100）**：检查是否手工打开了
  `accuracy.inject_fixed_adc_error` 且 `transfer_model=paper_sndr_surrogate`
  ——两者叠加会把 SQNR 从 37 dB 压到 17.5 dB。config 校验会直接拒绝该组合。
- **CUDA OOM**：精度侧降 `--vector-chunk`；下游侧降 `--max-items` 或
  `--max-length`。
- **Qwen3 能效与 OPT 几乎相同**：这是预期的——解析模型下能效主要由数据
  通路与分块映射决定，模型规模影响的是总能量与时延，不是 TOPS/W。
- **验证代码完好**：
  `cd simulator && python -m unittest discover -s absmx_simulator/tests -v`
  （应 26/26 通过）
