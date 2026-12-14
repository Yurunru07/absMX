# ε 扫描 + PPL 消融实验运行指令（OPT-350M / OPT-125M）

本页保留 2026-07-25 的历史实验入口。当前五模型、四长度和全模型矩阵乘法修回实验见 [README_修回实验.md](README_修回实验.md)。

生成日期：2026-07-25（v3）。本文档描述在另一台机器（建议带 GPU）上完成
论文 §5.2 误差建模消融 与 §5.4"准入机制分析"所需全部数据的步骤。

## 0. v3 变更日志（务必先读——之前 eps_off 等旧结果需作废重跑）

v2 包曾出现 **PPL 崩溃到三万级** 的问题，已定位并修复，三处：

1. **双重 ADC 误差注入被禁止**：`paper_sndr_surrogate`（37 dB 实测校准替身）
   与旧版概率码误差模型（`inject_fixed_adc_error` / `existing_probabilistic`）
   同时启用时，会把 partial SQNR 从 37 dB 打到 ~17.5 dB。config 校验层现在
   **直接拒绝**这种配置组合；两个配置生成器已改为不再同时打开二者。
2. **随机流（SC）误差注入位置修正**：从"逐 4-bit digit 内注入"改为
   "digit 合并后的块级结果上注入"，消除了被 `2^shift` 重组放大 16 倍的
   问题。修复后 SC 单独腿的 PPL 影响 <0.5%，与旧论文"SC 误差可忽略"的
   结论一致。
3. **ADC 有效信号窗口标定**：`fixed_adc_model.full_scale_fraction` 从
   假设值 0.15 校准为 **0.04**——目标是让典型 MAC 结果占码域约 50%
   利用率（原 0.15 下实测利用率仅 0.131，导致固定幅度的 SC/MBS 噪声被
   相对放大）。该值是**工作负载统计标定**，不是电路满摆幅的直接换算；
   若后续有电路实测的典型信号范围，请覆盖此值并重跑。

**验证结果**（OPT-125M，1×512 token，FP 基线 PPL=28.256）：

| 消融腿 | PPL | 相对 FP |
|---|---:|---:|
| 理想 MXINT8 | 28.130 | −0.4% |
| + EFAC 准入（budget, ε=2⁻⁶） | 28.154 | −0.4% |
| + 随机流 | 28.221 | −0.1% |
| + ADC/MBS | ~29.1（f=0.04 下预期，未重新冒烟确认） | ~+3% |
| **全部误差 + 准入** | **29.111** | **+3.0%** |

回归测试 26/26 通过。**任何早于本次的 `eps_off` / `all_errors` 等结果一律作废，用本包重新生成配置并重跑。**

## 0.1 本包相对原始审查包的新增内容

| 文件 | 作用 |
|---|---|
| `scripts/current/opt350m_wikitext2_budget_sweep.py` | **预算规则**（论文式 4/5 贪心准入）跳过率扫描；输出各 ε 的拒绝率、实测累计误差 U（均值/最大值）与策略轨迹 |
| `scripts/current/run_epsilon_power_sweep.py` | 对每个 ε 运行解析功耗模型，汇总 prefill/decode 能效 |
| `scripts/current/gen_epsilon_accuracy_configs.py` | 生成 6 份端到端精度配置（ε=off, 2⁻⁸…2⁻⁴），已含 MBS+SC+ADC 全部误差源 |
| `scripts/current/gen_ppl_ablation_configs.py` | 生成 5 档 PPL 消融配置（理想MXINT8/+EFAC/+随机/+ADC-MBS/全部误差） |
| `configs/review_candidates/epsilon_sweep/*.yaml` | ε 扫描精度配置（已生成，模板路径需按机器覆盖） |
| 仿真器 `policy.admission_rule=budget` + `policy.error_budget` | 精度后端支持真实预算规则（贪心、累计误差有界） |
| 仿真器 `fixed_adc_model.mbs_error_enabled` + `mbs_sigma_full_scale_fraction`（0.000823） | MBS 阵列侧加权误差，按 Fig.14(c) 中间值 0.741 mV 标定 |
| 仿真器 `fixed_adc_model.sc_stream_enabled` + `sc_stream_length`（7）+ `sc_field_bits`（3） | 随机比特流误差，二项分布无偏采样 |
| 仿真器 `fixed_adc_model.transfer_model=ideal` | 精确重构（跳过 ADC/MBS/码误差），用于单误差源隔离消融 |
| 仿真器 `accuracy.vector_chunk`（默认 64） | 精确 ADC 路径按 token 分块，修复长序列 OOM/卡死 |

能量/面积常数均为 2026-07-24 签核值：宏 37.45 pJ、被跳 bank ADC 退款
1.4 pJ、搬运 150 fJ/bit 聚合链、EFAC 158.01 pJ/wave 与 0.11151 mm²。

## 1. 环境准备

```powershell
cd <解压目录>\absMX_evaluation_review_bundle_20260723
python -m pip install -r requirements_review.txt
```

需要本机可用的：
- OPT-350M（ε 扫描）与 OPT-125M（可选，快速消融冒烟）权重快照
- WikiText-2-raw-v1 数据集缓存（或允许联网首次下载）

若与源机器路径不同，用命令行参数覆盖（见下），不必改代码。

## 2. 步骤 A：生成预算规则轨迹（GPU 约数分钟，CPU 约 1 小时）

```powershell
python .\scripts\current\opt350m_wikitext2_budget_sweep.py `
  --model-dir <OPT-350M快照目录> `
  --dataset-cache <HF数据集缓存目录>
```

产出（traces/ 下）：
- `opt350m_wikitext2_group32_budget_sweep.csv/.json` —— 各 ε 的拒绝率与
  **实测 U 均值/最大值**（检查 `realized_u_max ≤ epsilon` 必须对每行成立，
  这是论文"界 vs 实测"面板的数据）
- `opt350m_wikitext2_group32_budget_2m{4,5,6,7,8}_trace.csv` —— 各 ε 策略轨迹
- `wikitext2_uniform_8x1024_texts.json` —— 精度评估输入文本

## 3. 步骤 B：能效随 ε（秒级）

```powershell
$env:PYTHONPATH="$PWD\simulator"
python .\scripts\current\run_epsilon_power_sweep.py
```

产出：`results/epsilon_power/epsilon_power_summary.csv`
（6 行：off + 5 个 ε；含 prefill/decode TOPS/W、能耗、跳过率、流量削减）

## 4. 步骤 C：PPL 随 ε（GPU 时长主导，6 次运行，OPT-350M）

**先重新生成配置**（v3 已修复双重注入与 SC 位置，务必重新生成，不要用旧配置文件）：

```powershell
python .\scripts\current\gen_epsilon_accuracy_configs.py
```

```powershell
cd simulator
$env:PYTHONPATH=(Get-Location).Path
foreach ($tag in @('off','2m8','2m7','2m6','2m5','2m4')) {
  python -m absmx_simulator.cli accuracy `
    --config ..\configs\review_candidates\epsilon_sweep\opt350m_eps_${tag}_accuracy.yaml `
    --output-dir ..\results\epsilon_accuracy\eps_${tag}
}
```

说明：
- `eps_off` 同时输出 FP16 基线（run_baseline=true），其余 5 个只跑 absMX 路径；
- 每次运行 8 个 1024-token 窗口；显存不足时把 YAML 里
  `accuracy.vector_chunk` 从 64 降到 32 或 16（只影响速度，不影响数值）；
- 如果精度配置里的 `model_dir` 路径不对，直接编辑 YAML 顶部该字段；
- 若某腿仍出现 PPL 数量级异常（如 >100），先检查该配置是否误开了
  `inject_fixed_adc_error: true` 与 `paper_sndr_surrogate` 共存——现在
  config 校验会直接报错拒绝此类配置，不应再发生。

## 5. 步骤 D（可选）：PPL 消融五档，快速用 OPT-125M 冒烟或正式用 OPT-350M

```powershell
cd ..
python .\scripts\current\gen_ppl_ablation_configs.py `
  --model-dir <模型快照目录> `
  --out-dir configs\review_candidates\ablation_run `
  --max-samples 8 --max-length 1024

cd simulator
$env:PYTHONPATH=(Get-Location).Path
foreach ($tag in @('ideal_mxint8','efac_only','sc_only','adc_mbs_only','all_errors')) {
  python -m absmx_simulator.cli accuracy `
    --config ..\configs\review_candidates\ablation_run\ablation_${tag}.yaml `
    --output-dir ..\results\ablation_run\${tag}
}
```

五档对应论文表格：理想 MXINT8（含 FP 基线）、+EFAC 准入误差、+随机路径
误差、+ADC/MBS 误差、全部误差叠加（含准入）。

## 6. 回传清单（发回给撰写侧）

1. `traces/opt350m_wikitext2_group32_budget_sweep.csv` 与 `.json`
2. `results/epsilon_power/epsilon_power_summary.csv`
3. `results/epsilon_accuracy/eps_*/` 下的全部 JSON 汇总
4. `results/ablation_run/*/` 下的全部 JSON 汇总（如跑了步骤 D）
5. 运行日志中的告警（如有）

## 7. 故障排除

- **离线环境**：设 `$env:HF_DATASETS_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'`
  并确认缓存目录参数正确；
- **CUDA OOM（步骤 A）**：加 `--output-channel-chunk 256`；
- **CUDA OOM（步骤 C/D）**：降低 `vector_chunk`；仍不行改 `device: cpu`（慢）；
- **PPL 数量级异常**：确认未手工把 `inject_fixed_adc_error` 与
  `paper_sndr_surrogate` 同时打开（config 会报错拒绝，若绕过校验直接改了
  JSON/YAML 请恢复默认）；
- **验证代码完好**：`cd simulator; $env:PYTHONPATH=(Get-Location).Path;`
  `python -m unittest discover -s absmx_simulator\tests -v`（应 26/26 通过）。
