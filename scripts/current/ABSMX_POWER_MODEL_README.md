# absMX Power Model

This script estimates on-chip energy for absMX-style OPT inference. The
default scope is now FFN-only, including prefill GEMM and decode GEMV.

Path:

```bash
python py/absmx_power_model.py
```

## Scope

Default included scope:

- FFN FC1 and FC2 during prefill. These are GEMM workloads.
- FFN FC1 and FC2 during decode. These are GEMV workloads.
- CIM macro compute energy.
- Tile-level non-macro/non-buffer compute energy.
- Chip SRAM/buffer read-write traffic energy.
- Tile register-buffer write traffic energy.
- Chip-level numeric weight-window and input-vector update energy.

Excluded:

- HBM/off-chip memory energy.
- QKV, attention output projection, QK/PV attention GEMMs, and LM head unless `--scope all` is used.
- Softmax, layernorm, activation function, embedding lookup, and control logic not covered by the supplied energy numbers.
- Leakage, unless you later add it as a separate term.

## OPT-350M Resident-Window Assumption

The default chip traffic model is `resident`, matching the stated 4x4 tile
array capacity:

```text
resident matrix window = 1024 x 64 MXINT8 weights
```

For OPT-350M:

- `hidden_size = 1024`
- `ffn_dim = 4096`
- `num_hidden_layers = 24`

Therefore:

- FFN FC1 uses a `1024 x 4096` matrix, split into `64` resident windows per layer.
- FFN FC2 uses a `4096 x 1024` matrix, split into `4 x 16 = 64` resident windows per layer.
- One full FFN pass scans `128` resident windows per layer, or `3072` resident windows for all 24 layers.

In prefill, each resident weight window is loaded once and reused across
`seq_len` input vectors. In decode, each generated token must scan the FFN
resident windows again, so weight movement is much larger per token.

## Default Energy Inputs

The defaults are the current provided data:

| Parameter | Default |
|---|---:|
| Chip buffer / CIM SRAM read-write energy | `30.9425 fJ/bit` |
| Tile buffer register write energy | `3.587 fJ/bit` |
| One CIM macro computation | `82664.7 fJ` |
| Tile modules except CIM macro and buffer, one computation | `79628 fJ` |
| Numeric update for one resident weight window | `64 * 50994 fJ` |
| Numeric update for one resident input vector | `50994 fJ` |

Override them directly:

```bash
python py/absmx_power_model.py \
  --model opt-1.3b \
  --seq-len 512 \
  --sram-rw-fj-per-bit 30.9425 \
  --tile-reg-write-fj-per-bit 3.587 \
  --cim-macro-compute-fj 82664.7 \
  --tile-other-compute-fj 79628 \
  --numeric-weight-update-fj-per-window 3263616 \
  --numeric-input-update-fj-per-vector 50994
```

The numeric update terms are counted at resident-window granularity:

```text
resident_windows = ceil(K / resident_k) * ceil(N / resident_n)
weight_updates = repetitions * resident_windows
input_updates = repetitions * M * resident_windows
```

## Mapping Model

Each GEMM `(M x K) * (K x N)` is mapped as:

```text
tile_invocations = repetitions * M * ceil(K / 256) * ceil(N / 16)
macro_invocations = tile_invocations * 8
```

This follows the paper description:

- One tile computes a `256 x 16` MXINT8 matrix-vector multiplication.
- One tile contains 8 CIM macros.
- One macro computes a `32 x 16` matrix-vector product.

Useful MACs and mapped MACs are both reported, so padding overhead is visible through utilization.

The two compute-energy parameters are interpreted as MVM energies with
unchanged weights:

- `--cim-macro-compute-fj`: one `32 x 16` CIM macro MVM.
- `--tile-other-compute-fj`: one tile-level MVM's non-CIM/non-buffer modules.

Therefore, weight traffic is not charged once per input vector by default.
Weights are counted once per weight tile and reused across the M dimension.
Disable that with:

```bash
python py/absmx_power_model.py --no-weight-reuse-across-m
```

## SRAM Traffic Model

The script has three chip SRAM traffic granularities:

| Mode | Meaning |
|---|---|
| `resident` | Default. Counts each 4x4-tile resident matrix-window transfer. For the default hardware this is `1024 x 64`. |
| `tile` | Counts each single-tile transfer occurrence. This is more conservative when there is no broadcast/reuse across the 4x4 tile array. |
| `logical` | Counts only unique logical tensors entering/leaving the chip buffer for each GEMM. This gives a lower chip SRAM share when data is reused heavily. |

Use:

```bash
python py/absmx_power_model.py --chip-traffic-model resident
python py/absmx_power_model.py --chip-traffic-model logical
python py/absmx_power_model.py --chip-traffic-model tile
```

Adjust the resident matrix size:

```bash
python py/absmx_power_model.py --resident-k 1024 --resident-n 64
```

## Common Commands

FFN-only prefill GEMM plus decode GEMV for OPT-1.3B:

```bash
python py/absmx_power_model.py --model opt-1.3b --mode both --seq-len 512 --generated-tokens 1
```

FFN-only prefill GEMM:

```bash
python py/absmx_power_model.py --model opt-1.3b --mode prefill --seq-len 512
```

FFN-only decode GEMV:

```bash
python py/absmx_power_model.py --model opt-1.3b --mode decode --generated-tokens 1
```

Save per-workload CSV and summary JSON:

```bash
python py/absmx_power_model.py \
  --model opt-2.7b \
  --mode both \
  --seq-len 512 \
  --generated-tokens 1 \
  --csv py/absmx_power_opt27b_ffn_both.csv
```

Evaluate all GEMM terms instead of FFN-only:

```bash
python py/absmx_power_model.py --scope all --model opt-1.3b --seq-len 512 --generated-tokens 1
```

## Skip Estimation

Weight-only FFN skip estimate for OPT-350M:

```bash
python py/absmx_ffn_skip_estimator.py --csv py/absmx_opt350m_ffn_skip_weight_only.csv
```

Activation-aware sampled FFN skip estimate for OPT-350M:

```bash
python py/absmx_ffn_activation_skip_estimator.py --max-samples 1 --max-length 128
```

Apply estimated skip rates to the FFN power model:

```bash
python py/absmx_power_model.py \
  --model opt-350m \
  --mode both \
  --seq-len 512 \
  --generated-tokens 1 \
  --fc1-skip-rate 0.00182819 \
  --fc2-skip-rate 0.10171973
```

The current sampled activation-aware estimate for OPT-350M, using one local
C4 sample with `max_length=128`, is:

| Scope | Skip Rate |
|---|---:|
| FC1 | `0.182819%` |
| FC2 | `10.171973%` |
| Overall FFN | `5.177396%` |

The weight-only estimate with the strict `max_exp - block_exp > 6` rule is
`0%`, so the nonzero skip rate comes primarily from activation exponent
variation, especially FC2 inputs after FC1/ReLU.

Only count linear layers, excluding attention QK/PV and LM head:

```bash
python py/absmx_power_model.py \
  --scope all \
  --model opt-1.3b \
  --seq-len 512 \
  --no-include-attention \
  --no-include-lm-head
```

## Adjustable Dataflow Knobs

Use these to model reuse or residency assumptions:

| Option | Meaning |
|---|---|
| `--chip-input-multiplier` | Scales input/activation bits counted at chip SRAM level. |
| `--chip-weight-multiplier` | Scales weight bits counted at chip SRAM level. Set to `0` if weights are already resident and should not be counted. |
| `--chip-output-multiplier` | Scales output bits counted at chip SRAM level. |
| `--tile-input-multiplier` | Scales input bits written into tile registers. |
| `--tile-weight-multiplier` | Scales weight bits written into tile registers/CIM-facing staging. |
| `--tile-output-multiplier` | Scales output/partial-result bits written into tile registers. |
| `--padded-tile-traffic` | Counts full padded `256 x 16` tile traffic for edge tiles. Disabled by default. |
| `--no-include-mx-scales` | Removes MX block-scale metadata bits from SRAM/register traffic. |

Example: weights are preloaded, so chip SRAM should not count weight reloads:

```bash
python py/absmx_power_model.py --model opt-1.3b --seq-len 512 --chip-weight-multiplier 0
```
