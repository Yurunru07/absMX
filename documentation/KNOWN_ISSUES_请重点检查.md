# 已知问题与优先检查项

这个文件夹是审查快照，不表示当前所有数字已经得到最终签核。检查者应优先核对以下问题。

## P0：会直接改变论文能效结论

1. 统一仿真器 `config.py` 的默认 CIM 宏能量仍为 `82.6647 pJ/调用`。当前讨论认可的 absMX 宏值是由 `27.34 TOPS/W` 与一次 `32x16` MVM 的 `1024 operations` 反推得到的 `37.454279 pJ/调用`。候选功耗配置已经显式覆盖为 `37454.279444 fJ`，但默认源码尚未更新。
2. 统一仿真器仍按 `30.9425 fJ/bit` 的 chip SRAM 和 `3.587 fJ/bit` 的 tile register 分项计费，没有实现原文 decode 复现所使用的聚合 `150 fJ/bit` 完整片上搬运链。`150 fJ/bit` 是否包含 CIM SRAM 写入也没有物理分项证据。
3. `hardware.py` 当前把 skip 比例同时乘到 input、weight、output 和 scale 流量。控制器做决定前必须读取指数/scale 元数据，因此 scale 读取不应被完全跳过；最终输出写回与逐块 partial-output 流量也需要明确区分。
4. 当前延迟模型把平均活动比例直接乘到 digit cycles。若同一芯片 wave 中仍有任意宏活动，非结构化 skip 通常只省能量而不会按比例缩短 24/45 clk 延迟；除非证明存在压缩调度或整波跳过。
5. WikiText-2 的 `6.392927%` 是逐输出通道、逐 32 元素逻辑块的跳过率。若物理 `32x16` CIM 宏只能整体关闭，必须要求相关 16 个输出列全部满足跳过，物理宏关闭率会更低。当前功耗模型直接把逻辑比例映射为 macro invocation 比例，粒度尚未闭合。

## P1：会影响可复现性或结果解释

1. 原始 `opt350m_existing_skip_trace.csv` 来自 C4 抽样且使用 tile 内 8 块比较；它不应标记为 WikiText-2 或芯片级 32 块比较。
2. 新的 32 块 WikiText-2 轨迹使用 8 个均匀采样的 1024-token 窗口。它比单窗口稳健，但仍不是完整 WikiText-2 测试集穷举。
3. FC2 的 `K=4096` 被分成 4 个 `K=1024` 芯片 wave，每个 wave 内比较 32 块；没有跨全部 128 块求全局最大值。
4. `350.853 pJ` 按整个 4x4 tile 芯片每个并行 wave 计费，源码使用 `ceil(tile_invocations/16)`。需要对照实际控制器吞吐、流水和是否每个 FC1/FC2 wave 都运行一次。
5. MX 控制器面积当前用被替换的 16 个 BPU 总面积作占位值，没有综合结果。
6. HBM、NoC/DMA、时钟树、漏电和 CIM SRAM 写入尚未完整分项；当前结果属于片上动态能量下界或不完整口径。

## P2：历史兼容文件

1. `scripts/legacy_reference` 和 `results/legacy_reference` 中的动态 1/2/4 radix 实验已经不属于当前 admission-only 系统，只用于追溯历史结果。
2. `configs/original_snapshot` 保存了复制时的全部配置，其中 `historical_saved_opt350m.yaml`、`opt125m_dynamic_e2e.yaml` 等不是当前最终配置。
3. `results/current_snapshot` 是当前源码已有输出的原样快照，其中部分结果仍使用 `82.6647 pJ` 和旧跳过轨迹，不能作为修正后的最终结论。

