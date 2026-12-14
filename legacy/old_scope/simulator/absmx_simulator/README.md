# absMX：外部 MX 控制器准入/跳过模拟器

当前模拟器只保留两种状态：

- `admit`：执行完整 MXINT8，固定使用两次 4-bit 输入周期，即 `p=8, r=4`；
- `skip`：MX 控制器拒绝数据准入，不发生负载传输、CIM/ADC 计算、数值更新或混合加法器计算。

旧的 `8×1-bit`、`4×2-bit`、`2×4-bit` 基数选择策略已经从配置验证和命令入口中移除。配置中的活动模式只能是 `p=8,r=4`，跳过模式只能是 `p=0,r=4`。

## 1. 能耗参数

默认参数位于 `config.py`：

| 参数 | 数值 | 计费粒度 |
|---|---:|---|
| CIM macro | `82.6647 pJ` | 每个活动 macro 调用 |
| 混合加法器 | `2.134 pJ` | 每个活动 tile 调用 |
| 芯片共享 MX 控制器 | `350.853 pJ` | 每个 4×4 tile 并行计算波次 |
| chip SRAM 读写 | `30.9425 fJ/bit` | 被准入的数据位 |
| tile register 写入 | `3.587 fJ/bit` | 被准入的数据位 |
| resident 权重数值更新 | `3.263616 nJ/window` | 被准入的 resident window |
| resident 输入数值更新 | `50.994 pJ/vector` | 被准入的输入向量 |
| HBM | `0 pJ/bit` | 当前排除 |
| 芯片泄漏 | `0 W` | 当前排除 |

默认关闭旧的 Table V 能效反向校准：

```yaml
calibration:
  enabled: false
```

否则，修改动作能量后结果仍会被强制拉回旧的 `21.50/1.45 TOPS/W`，不能代表新的直接估算。

## 2. skip 规则

设某个 FC1/FC2 工作负载的准入比例为 `a`，跳过比例为 `1-a`。

以下能量乘以 `a`：

```text
CIM macro
混合加法器
chip SRAM 输入、权重、输出和尺度传输
tile register 输入、权重、输出和尺度写入
resident 权重数值更新
resident 输入数值更新
HBM 负载传输
```

MX 控制器必须先运行才能知道是否准入，因此不乘以 `a`：

```text
E_MX_controller
=
ceil(tile_invocations / 16) × 350.853 pJ
```

全芯片只有一个 MX 控制器。每一波最多同时服务 16 个 tile，并分别控制这些 tile 内各 CIM macro 的输入搬运和计算准入。最后一个不足 16 tile 的波次仍计一次控制器能量。

## 3. 固定计算路径

每个活动块固定执行：

```text
1 clk pre-MAC
+ 1 clk charge-domain MAC
+ 10 clk 固定 6-bit SC-ADC
= 12 clk/digit
```

完整 MXINT8 使用两个 4-bit digit：

```text
prefill = 2 × 12 = 24 clk/tile invocation
decode  = 21 + 2 × 12 = 45 clk/tile invocation
```

当前没有给出 MX 控制器自身延迟，所以只加入了控制器能量，没有额外加入控制器周期。

## 4. OPT-350M 现有 skip 轨迹

文件：`examples/opt350m_existing_skip_trace.csv`

| 工作负载 | skip | admit |
|---|---:|---:|
| FC1 | `0.182819%` | `99.817181%` |
| FC2 | `10.171973%` | `89.828027%` |
| 按 macro 调用平均 | `5.177396%` | `94.822604%` |

运行：

```powershell
cd py
python -m absmx_simulator.cli analytic `
  --config absmx_simulator\configs\existing_skip_opt350m.yaml `
  --output-dir absmx_simulator\results\mx_controller_existing_skip
```

默认工作负载为：

```text
OPT-350M
FFN FC1 + FC2
prefill = 512 tokens
decode = 1 generated token
batch size = 1
```

对应结果：

```text
prefill = 12.010469 TOPS/W
decode  = 4.138715 TOPS/W
```

复现论文 Figure 18 的 `prefill=1024、decode=128` 工作负载：

```powershell
python -m absmx_simulator.cli analytic `
  --config absmx_simulator\configs\existing_skip_opt350m_paper.yaml `
  --output-dir absmx_simulator\results\mx_controller_existing_skip_paper
```

对应结果：

```text
prefill = 12.032863 TOPS/W
decode  = 4.138715 TOPS/W
```

## 5. 输出字段

主要新增字段：

```text
active_fraction
skip_fraction
mx_controller_invocations
mx_controller_energy_fj
hybrid_adder_energy_fj
chip_traffic_reduction_fraction
tile_traffic_reduction_fraction
```

`tile_other_energy_fj` 暂时保留为兼容字段，其数值与 `hybrid_adder_energy_fj` 相同；它不再包含 BPU。

## 6. 当前边界

- MX 控制器按一次 4×4 tile 并行波次计费；
- MX 控制器延迟尚未提供；
- 全芯片 MX 控制器面积暂时使用 16 个原 BPU 的总面积预算，需要用综合结果替换；
- HBM、片上网络、DMA、时钟树和漏电仍未计入；
- skip 比例是聚合比例，解析模型没有模拟逐块排队、资源争用或不规则执行；
- 低层数值工具仍保留 digit 分解函数用于历史结果读取和单元测试，但策略配置与公开命令不能再选择 1-bit 或 2-bit digit。

## 7. 测试

```powershell
cd py
python -m unittest discover -s absmx_simulator\tests -v
```

测试覆盖：

- 固定 `p=8,r=4`；
- 混合 radix 配置被拒绝；
- 完全 skip 时负载传输、CIM、ADC、数值更新和混合加法器能量均为零；
- 完全 skip 时 MX 控制器能量仍然存在；
- OPT-350M 现有 FC1/FC2 skip 轨迹的能效回归。
