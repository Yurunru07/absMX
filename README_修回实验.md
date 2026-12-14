# IEEE IoT-J 修回实验

正式入口为 scripts/current/run_revision.py。默认模型为 OPT-125M、OPT-350M、OPT-1.3B、Qwen3-4B 和 Qwen3-8B。默认输入/输出长度为 1024/128、1024/512、128/512、128/1024。

## 回传结果

| 文件 | 对应结果 | 口径 |
| --- | --- | --- |
| 01_efda.csv | ε 扫描 | 关闭 EFDA、2⁻⁸ 到 2⁻⁴，固定 L=7，包含整段续写 PPL、整请求和两阶段 TOPS/W、准入率和搬运量 |
| 02_stream.csv | 随机位流扫描 | L=3/7/15/31，固定 ε=2⁻⁶，包含整段续写 PPL、整请求和两阶段能效、延迟 |
| 03_hellaswag.csv | Fig. 16 | 同一模型和样本上比较 Ideal MXINT8 与 absMX 的 acc、acc_norm，准确率为 0–1 |
| 04_energy_efficiency.csv | Fig. 18 | absMX、a-MX、b-MX、Cambricon-CIM，分 prefill 和 decode |
| 05_incremental.csv | Fig. 19 | a-MX、+EFAC、+Hybrid data flow、absMX，每阶段分别以 a-MX 归一化 |
| 06_energy_breakdown.csv | Fig. 20 | 各阶段 CIM macro、EFAC、HSAA、Bias & accumulation、Data movement、Leakage 的能量及占比 |
| 07_table_ii.csv | 表 II 明细 | 五模型 × WT2/LAMBADA × 六种精度工况，共 60 项 PPL，附样本数、评分 token 数和相对 BF16 变化 |
| 07_table_ii_wide.csv | 表 II 宽表 | 每个模型一行，列顺序对应论文的 BF16、MXINT8、E_EFDA、E_SC、E_Macro 和组合误差 |
| revision_status.json | 完整性 | 待补的模型结果、位流能耗和增量档标定 |

扫参 CSV 每个工况一个 PPL，根据提示词后全部 D 个真实输出目标的负对数似然计算。第一个目标来自 prefill，此后逐 token decode。`request_tops_per_w` 用两阶段总操作数除以两阶段总能耗，操作数以一 MAC 等于两次操作计。ε 扫描以关闭 EFDA 为参考，位流扫描以 L=7 为参考。两条扫描共享 ε=2⁻⁶、L=7 工况。原始工况 JSON 保存拒绝率、配置、种子与轨迹，可用 collect 重新计费。HellaSwag 使用零样本续写候选的对数似然，acc_norm 按候选续写字符数归一化。

`table-ii` 对每条文本最多保留 1024 个输入 token，累计所有可预测的下一 token 的负对数似然。WT2 默认用包内 `traces/wikitext2_uniform_8x1024_texts.json`；LAMBADA 用每条文本的整段 PPL，保留实际长度。每个数据集默认按文件顺序取 8 条可评分文本，六档使用相同的 token 序列。LAMBADA 支持每行一条文本的 TXT、`{"texts": [...]}` JSON，或每行一个 `{"text": "..."}` 的 JSONL。使用旧实验的 LAMBADA 原样本文件可以固定样本口径。

六档分别为 BF16、Ideal MXINT8、仅 EFDA（ε=2⁻⁶）、仅 SC（L=7）、仅 ADC+MBS 宏误差、组合误差（ε=2⁻⁶、L=7）。各档使用当前修回版的全矩阵乘法后端和注意力误差设置。相对变化按 `100 × (PPL / PPL_BF16 − 1)` 计算。各工况逐档保存，重复执行相同命令可以续跑。旧版 `run_accuracy_matrix.py` 保留作历史参考。

## 口径与标定

数值路径覆盖 FFN、Q/K/V 和输出投影、QKᵀ、PV、LM head 与 OPT-350M 的输入输出投影。双侧偏置按块补偿后乘共享尺度，只有准入块进入累加。softmax、RoPE 等由原模型计算，其主机开销在性能边界之外。数值模式复用 Hugging Face eager attention 的因果掩码和 KV cache。性能为解析估算，按阶段和算子聚合实测准入比例。指数元数据保留，复用输入和 prefill 共享权重的搬运保守计费。外部搬运量按逻辑操作数统计。要将外部存储能耗计入能效分母，在配置的 energy 节填写 hbm_pj_per_bit 与相应 provenance。默认 0 时只计费片上搬运。Cambricon-CIM 使用同工艺的机制模型。

位流长度 L 采用 3+L 个 ADC 转换周期作为时序估计。sc_energy_by_stream_length 以 3、15、31 为整数键，各档填写 macro_baseline_fj、adc_skip_saving_fj_per_block、hybrid_adder_fj_per_tile_invocation 和 provenance。宏能量是两 digit 的 32×16 MVM，ADC 节能是同一个 MVM 中关闭一个 bank 的差值，HSAA 能量按 tile 调用计。缺少对应配置时，表保留 PPL 和延迟。7 档沿用原有参数。

incremental_energy 使用 efac、hybrid 两个键，各档提供上述三项能量、macro_clocks_per_digit 和 provenance。两个中间档复用相同的 ε=2⁻⁶、L=7 准入轨迹，比较固定活动量下逐步加入机制的能效。填入各自的硬件参数后生成能效。缺少请求轨迹时，Fig. 20 输出全准入参考，variant 列注明参考档。正式图选 absmx 档。

当前修回配置使用 `fixed_adc_model.attention_hardware_errors: false`。Q/K/V/O、QKᵀ、PV 均用 MXINT8 和各工况的 EFDA 准入掩码，数值评估采用理想 ADC 转换，关闭 MBS 和随机位流误差。FFN、LM head 等其他矩阵乘法按工况注入误差。能效模型继续计入注意力矩阵乘法、转换时序及数据搬运。此时位流扫描的 PPL 反映其他矩阵乘法的位流误差，能效反映整请求的配置。PPL、HellaSwag 和状态报告均记录 `attention_hardware_errors`。切换该设置后使用新输出目录，汇总时使用与数值评估相同的设置。

双侧偏置模式下，37 dB ADC 代理采用有效 ADC 窗口作为正弦峰值，沿用旧版 OPT 工作负载的经验参数。此前 Qwen3-0.6B 的单样本 8/2 隔离测试中，Ideal MXINT8 的 PPL 约为 1.02，仅给 QKᵀ 注入 ADC 误差后约为 4,155，仅给 PV 注入后约为 1.11。如需恢复注意力误差试验，可将 `attention_hardware_errors` 设为 `true`，并用 `fixed_adc_model.attention_calibration.qk` 和 `.pv` 分别配置 `full_scale_fraction`、`paper_sndr_db` 或 `mbs_sigma_full_scale_fraction`，每档附 `provenance`。量程应对应双侧 offset-binary 下 ADC 输入的有效信号窗口。

## A100 上机命令

从包根目录执行。准备本地 Hugging Face 快照，目录名为 `opt-125m`、`opt-350m`、`opt-1.3b`、`qwen3-4b`、`qwen3-8b`。建议使用 CUDA PyTorch 2.6 或更新版本、Transformers 4.51.3 和 safetensors 权重。传输整个工程文件夹。运行机器还需准备 LAMBADA 样本文件和有标签的 HellaSwag validation JSON/JSONL。HellaSwag 原始记录可含 ctx_a、ctx_b、activity_label、endings、label。扫参可直接使用交付包的 `traces/wikitext2_test.txt`。

~~~bash
python -m pip install -r requirements_review.txt
nvidia-smi
(cd simulator && python -B -m unittest discover -s absmx_simulator/tests -q)

python -B scripts/current/run_revision.py preflight --model-root /data/models --text-file traces/wikitext2_test.txt --output-dir results/revision

# 用独立目录跑短诊断，检查 Ideal、单项和组合误差及显存。
(cd simulator && python -B -m absmx_simulator.cli sensitivity --config ../configs/review_candidates/revision_llm.yaml --model qwen3-8b --model-dir /data/models/qwen3-8b --text-file ../traces/wikitext2_test.txt --lengths 128/8 --max-samples 1 --epsilons 0 0.015625 --streams 7 --device cuda --dtype bfloat16 --vector-chunk 8 --resume --output-dir ../results/qwen3-8b_pilot)

python -B scripts/current/run_revision.py table-ii --models opt-125m opt-350m --model-root /data/models --lambada /data/lambada_test.jsonl --max-samples 1 --output-dir results/table_ii_pilot

python -B scripts/current/run_revision.py table-ii --model-root /data/models --lambada /data/lambada_test.jsonl --output-dir results/revision
python -B scripts/current/run_revision.py sensitivity --model-root /data/models --text-file traces/wikitext2_test.txt --output-dir results/revision
python -B scripts/current/run_revision.py hellaswag --model-root /data/models --hellaswag /data/hellaswag_val.jsonl --output-dir results/revision
python -B scripts/current/run_revision.py collect --output-dir results/revision
~~~

首次可用 `--models opt-125m --lengths 128/8 --max-samples 1` 或 `--max-items 2` 在独立目录验证，并给 collect 传入相同的模型和长度选项。模型快照目录可用 `--model-path NAME=PATH` 单独指定。主扫参默认四种请求长度、每种四个样本、种子 7，每对长度运行 9 个待比较工况与 1 个 Ideal MXINT8 工况，另跑浮点参考。用 `--with-isolations` 追加 EFDA-only、SC-only 和 analog-only 诊断。HellaSwag 默认评估全部可用样本。扫参逐工况保存并自动续跑。变更种子、语料、精度、软件或配置时，为新的数值实验指定新的目录。CPU 上可直接运行 collect。备齐新的电路能耗参数后，用 `--config` 指定新配置重跑 collect，复用原始 PPL 和轨迹。
