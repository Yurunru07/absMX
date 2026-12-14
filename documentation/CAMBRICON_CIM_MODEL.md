# Cambricon-CIM 基线建模依据

日期：2026-07-28。本文件记录 `simulator/absmx_simulator/datapaths.py` 中
`cambricon-cim` 预设的每一个常数出处，以便审阅与复核。

## 论文信息

Cambricon-CIM: Enabling Energy-Efficient and Error-Resilient Analog CIM
Acceleration via Reformation of Coding Bases，2026 IEEE HPCA，
DOI 10.1109/HPCA68181.2026.11408520。

## 从论文中直接读到的事实

以下引文均来自本机的 PDF 文本提取
（`Cambricon-CIM_...extracted.txt`）。

1. **工艺节点与 ADC 分辨率**
   - "28 nm TSMC"（多处，含与 Raella、TPU 的 iso-area 对比表）
   - "Raella also adopts a 6-bit ADC with a much less dynamic range,
     Raella requires larger capacitors than Cambricon-CIM"
   → Cambricon-CIM 采用 **28 nm、6-bit ADC**。这与 absMX 相同，因此
     机制建模**无需跨节点折算**，消除了归一化偏差这一类质疑。

2. **功耗/面积分解（Table III）**
   ```
   ADC     1.39 W  38.72%   63.10 mm2   6.44%
   DAC     0.09 W   2.51%    6.78 mm2   0.69%
   ARRAY   0.53 W  14.76%  279.58 mm2  28.53%
   DIGITAL 0.94 W  26.18%  460.14 mm2  46.95%
    -ENCODE 0.21 W  5.85%   50.09 mm2   5.11%
    -DECODE 0.37 W 10.31%   41.52 mm2   4.24%
   ```
   总计 3.59 W / 980.07 mm²；模拟部分（ADC+DAC+ARRAY）占 **55.99%** 功耗。

3. **相对 Raella 的收益**
   - "Cambricon-CIM achieves 2.27× higher energy efficiency and 3.06×
     greater performance compared to a Raella-based charge-domain SRAM CIM
     accelerator"
   - "2.64∼3.66× speedup (3.06× on average) over Raella"
   - "<1% accuracy degradation compared to FP32"

4. **机制**
   - 单比特切片每个 INT8 点积需 64 次 ADC 操作；4-bit 切片"reduces the
     energy of single-bit slicing by 89.3% on average"，但直接使用会带来
     精度损失。Cambricon-CIM 通过重构编码基，在保持 6-bit ADC 的同时
     取得多比特切片的能效。

## 建模方式

**目标**：在与 absMX 完全相同的基底（同工艺、同阵列规模、同块大小、同映射、
同搬运计费）上体现 Cambricon-CIM 的**机制**，而不是复现其 980 mm² 芯片。
后者与 absMX 的规模差两个数量级，直接比较不成立。

**做法**：从 a-MX（本文的全模拟 MX-CIM 基线，宏能量 90 365 fJ 为实测值）
出发，施加两项来自论文的调整：

| 项 | 系数 | 出处 |
|---|---|---|
| 转换代价下降 | −50.6% | Cambricon-CIM 用 6-bit ADC；absMX 自身 Fig. 17 消融显示同样的 10-bit→6-bit ADC 降级带来 50.6% 计算功耗下降。两者达成 6-bit 的路径不同（编码基重构 vs 全数字对齐），但转换侧的节省按相同幅度建模。 |
| 编解码开销 | +28.9% | 其 Table III 中 ENCODE 5.85% + DECODE 10.31% = 16.16% 总功耗，相对模拟核心 55.99% 即 16.16/55.99 = 28.9%。 |

计算：
```
analog_core = 90 365 × (1 − 0.506)        = 44 640 fJ
macro       = 44 640 × (1 + 0.289)        = 57 525 fJ
```

**周期数**：沿用 12 clk/4-bit digit（与 absMX、a-MX 相同）。Cambricon-CIM
的多比特切片同样需要模拟转换相位，且其加速比来自减少 ADC 操作次数而非
缩短单次转换，故不改变每 digit 的周期数。

## 结果与交叉验证

OPT-350M、FFN、seq 1024、gen 128：

| 通路 | 宏能量 | prefill TOPS/W | decode TOPS/W |
|---|---:|---:|---:|
| absMX | 37 450 fJ | 20.034 | 1.443 |
| a-MX | 90 365 fJ | 9.962 | 1.345 |
| b-MX | 196 800 fJ | 4.894 | 1.180 |
| Cambricon-CIM | 57 525 fJ | 14.639 | 1.406 |

absMX 相对倍数（prefill）：a-MX **2.011×**、b-MX **4.094×**、
Cambricon-CIM **1.369×**。

**交叉验证**：1.369× 与原稿（MICRO 投稿版）报告的 1.40× 相互独立地吻合。
本次建模的三个输入（28 nm、6-bit ADC、Table III 功耗分解）全部来自
Cambricon-CIM 论文，50.6% 来自 absMX 自身的消融实验，没有任何参数是为了
匹配 1.40× 而选择的。

## 局限与论文中应如何表述

1. **这是机制模型，不是实测复现。** 正文必须明确写出：我们在自己的基底上
   建模其编码基重构机制，而非复现其芯片；其报告的 2.27×/3.06× 是相对
   Raella 而非相对本文基线，不能直接搬用。
2. **50.6% 是类比而非其论文报告值。** 该系数来自 absMX 自己的 ADC 降级
   消融，理由是两者最终都工作在 6-bit ADC。若审稿人要求，可改用其
   "4-bit slicing reduces single-bit slicing energy by 89.3%" 另做一版
   敏感性分析。
3. **未建模其精度机制。** 其 <1% 精度损失依赖 range/base 搜索，本文的
   基线对比只关注能效，精度侧不作声称。
4. **若能取得可直接比较的宏级实测值，应替换本模型。** 修改
   `datapaths.py` 中 `_ADC_RESOLUTION_SAVING` 与
   `_CAMBRICON_ENCODE_DECODE_OVERHEAD` 两个常数即可。
