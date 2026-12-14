# absMX 修回实验待补电路标定

项目的 `configs/review_candidates/revision_llm.yaml` 将位流档、增量档和外存能耗留作输入。已有 L=7 参数由原配置提供。下表可转交电路仿真和综合资料的负责人。

| 配置项 | 硬件工况 | 两个 4-bit digit 的 32×16 MVM 宏总能耗 | 同一次 MVM 关闭一个 ADC bank 的能耗差 | 单次 tile 调用的 HSAA 或该档对应累加器能耗 | 每个 4-bit digit 的宏周期数 |
| --- | --- | --- | --- | --- | --- |
| `sc_energy_by_stream_length.3` | absMX，L=3 | 待填 | 待填 | 待填 | 项目按 3+L 计算 ADC 转换周期 |
| `sc_energy_by_stream_length.15` | absMX，L=15 | 待填 | 待填 | 待填 | 同上 |
| `sc_energy_by_stream_length.31` | absMX，L=31 | 待填 | 待填 | 待填 | 同上 |
| `incremental_energy.efac` | a-MX + EFAC，ε=2⁻⁶、L=7 的活动轨迹 | 待填 | 待填 | 待填 | 待填 |
| `incremental_energy.hybrid` | a-MX + EFAC + Hybrid data flow，同一活动轨迹 | 待填 | 待填 | 待填 | 待填 |

三个能耗字段依次为 `macro_baseline_fj`、`adc_skip_saving_fj_per_block`、`hybrid_adder_fj_per_tile_invocation`。可提供 fJ 或 pJ 原始值，录入 YAML 时 1 pJ = 1000 fJ。宏周期字段为 `macro_clocks_per_digit`，单位 cycles/digit。ADC 节能可提供同工况下全部 bank 开启与关闭一个 bank 的两次积分结果，由两者相减得到。若能耗报告只给功率，请附积分窗口或调用频率。

每档请附报告或可复现的文件位置，标明页码、表格行、仿真用例或波形，以及工艺、电压、频率、PVT 和输入活动条件。这些信息写入该档的 `provenance`。若某硬件档缺少 HSAA，请标明该档实际使用的累加路径及其能耗计费归属。

`energy.hbm_pj_per_bit` 需要论文采用的外存类型或型号、接口或速率、传输方向和统计边界，以及每比特能耗（pJ/bit）。请附论文、数据手册或测量报告的具体位置，并注明数字覆盖 DRAM 芯片、内存控制器和 I/O 中的哪些部分。引用写入 `energy.provenance.hbm_pj_per_bit`。旧配置的来源注记记载了排除外部 LPDDR 流量能耗的历史决定，原包没有提供正式修回口径对应的系数。

收到原始数据后，用同一正式 YAML 完成三项规定的试跑和耗时检查，再按 preflight、table-ii、sensitivity、hellaswag、collect 的顺序执行正式任务。
