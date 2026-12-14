"""Baseline datapath presets for iso-technology comparison.

All presets share the same array size, block size, workload mapping, and
data-movement accounting; they differ only in the compute datapath.  This
keeps any energy gap attributable to the datapath itself rather than to
technology, format, or mapping (paper Section 5.1).

Per-invocation macro energies are user-supplied circuit values (2026-07-28).
Macro clock counts are expressed per 4-bit input digit; an 8-bit activation
always takes two digits, so the per-MAC clock count is twice this value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class DatapathPreset:
    name: str
    description: str
    # Energy per 32x16 INT8 mantissa MVM invocation.
    macro_energy_fj: float
    # Clocks per 4-bit input digit inside the macro.
    macro_clocks_per_digit: float
    # Whether the exponent-first admission controller is present.
    enable_admission: bool
    # Per-bank ADC energy refunded when a bank inside an invoked macro is
    # gated off.  Only meaningful when enable_admission is true.
    adc_skip_saving_fj_per_block: float
    # Whether the datapath pays the chip-shared controller energy.
    charge_controller: bool
    provenance: str


# absMX: 1 clk pre-MAC + 1 clk charge-domain MAC + 10 clk SC-ADC conversion.
_ABSMX_CLOCKS_PER_DIGIT = 12.0

# --- Cambricon-CIM model -----------------------------------------------------
# Cambricon-CIM (HPCA'26, doi 10.1109/HPCA68181.2026.11408520) is an SRAM
# charge-domain CIM accelerator that reforms the coding bases of multi-bit
# slicing so accurate INT8 dot products can be produced with a low-resolution
# ADC, at the cost of encode/decode logic.  Every constant below is taken from
# that paper; see documentation/CAMBRICON_CIM_MODEL.md for the extracted
# source lines.
#
# Reported facts used here:
#   * 28 nm TSMC, 6-bit ADC  -> same technology and ADC resolution as absMX,
#     so no cross-node scaling is needed for the mechanism model.
#   * Power breakdown (Table III): ADC 38.72%, DAC 2.51%, ARRAY 14.76%,
#     DIGITAL 26.18% of which ENCODE 5.85% and DECODE 10.31%.
#     Analog parts (ADC+DAC+ARRAY) = 55.99% of 3.59 W total.
#
# We model the mechanism on our own measured substrate rather than reproducing
# their 980 mm^2 chip: start from a-MX (the straightforward accurate analog
# MX-CIM), apply the conversion-cost reduction that a 6-bit rather than 10-bit
# ADC brings, then add the encode/decode overhead their technique requires.
_A_MX_MACRO_ENERGY_FJ = 90365.0
# absMX's own ablation (paper Fig. 17): moving alignment out of the analog
# domain drops the ADC requirement from 10 to 6 bits and cuts compute power by
# 50.6%.  Cambricon-CIM reaches the same 6-bit ADC by a different route
# (coding-base reformation), so the conversion-side saving is modeled as equal.
_ADC_RESOLUTION_SAVING = 0.506
# Encode/decode logic is the price of coding-base reformation, expressed
# relative to the analog core it serves: (5.85 + 10.31) / 55.99 of Table III.
_CAMBRICON_ENCODE_DECODE_OVERHEAD = (5.85 + 10.31) / 55.99


def _cambricon_macro_energy_fj() -> float:
    """Macro energy for the coding-base-reformation mechanism on our substrate."""

    analog_core = _A_MX_MACRO_ENERGY_FJ * (1.0 - _ADC_RESOLUTION_SAVING)
    return analog_core * (1.0 + _CAMBRICON_ENCODE_DECODE_OVERHEAD)

PRESETS: Dict[str, DatapathPreset] = {
    "absmx": DatapathPreset(
        name="absMX",
        description=(
            "Proposed analog-binary-stochastic hybrid datapath with MBS weight "
            "mapping, hybrid SC-ADC, HSAA accumulation, and EFAC admission."
        ),
        macro_energy_fj=37450.0,
        macro_clocks_per_digit=_ABSMX_CLOCKS_PER_DIGIT,
        enable_admission=True,
        adc_skip_saving_fj_per_block=1400.0,
        charge_controller=True,
        provenance=(
            "macro 37.45 pJ from macro EE 27.34 TOPS/W with 1024 OPs per "
            "32x16 MVM; 1.4 pJ per-bank ADC refund (user-supplied)"
        ),
    ),
    "a-mx": DatapathPreset(
        name="a-MX",
        description=(
            "Straightforward all-analog MX-CIM one would build by default: "
            "C-2C mantissa mapping, full SAR-ADC conversion, analog-domain "
            "alignment, conventional binary adder tree, no admission."
        ),
        macro_energy_fj=90365.0,
        macro_clocks_per_digit=_ABSMX_CLOCKS_PER_DIGIT,
        enable_admission=False,
        adc_skip_saving_fj_per_block=0.0,
        charge_controller=False,
        provenance="user-supplied 2026-07-28: 90.365 pJ per 32x16 MVM; same macro cycle count as absMX",
    ),
    "b-mx": DatapathPreset(
        name="b-MX",
        description=(
            "All-digital binary MAC datapath: no analog conversion, but a full "
            "digital multiply-accumulate array and adder tree; no admission."
        ),
        macro_energy_fj=196800.0,
        macro_clocks_per_digit=2.0,
        enable_admission=False,
        adc_skip_saving_fj_per_block=0.0,
        charge_controller=False,
        provenance=(
            "user-supplied 2026-07-28: 196.8 pJ per 32x16 MVM; 2 clocks per "
            "digit (no ADC conversion phase)"
        ),
    ),
    "cambricon-cim": DatapathPreset(
        name="Cambricon-CIM",
        description=(
            "Analog CIM with reformed coding bases: the minimal coding base is "
            "selected per operand group so fewer analog cycles and ADC "
            "conversions are needed, at the cost of encoding logic. Modeled "
            "here on the same MXINT8 mantissa path as a-MX."
        ),
        macro_energy_fj=_cambricon_macro_energy_fj(),
        macro_clocks_per_digit=_ABSMX_CLOCKS_PER_DIGIT,
        enable_admission=False,
        adc_skip_saving_fj_per_block=0.0,
        charge_controller=False,
        provenance=(
            "Mechanism model on our own 28 nm substrate, parameterized only by "
            "values reported in Cambricon-CIM (HPCA'26): same 28 nm TSMC node "
            "and same 6-bit ADC as absMX, so no cross-node scaling is applied. "
            "Starting from the a-MX macro (90.365 pJ), the 6-bit conversion "
            f"requirement removes {_ADC_RESOLUTION_SAVING:.1%} of compute power "
            "(absMX Fig. 17 ablation for the identical 10-bit to 6-bit ADC "
            "reduction), and encode/decode logic adds "
            f"{_CAMBRICON_ENCODE_DECODE_OVERHEAD:.1%} relative to the analog "
            "core ((5.85 + 10.31) / 55.99 of their Table III power breakdown). "
            "This models their mechanism rather than reproducing their 980 mm2 "
            "chip; see documentation/CAMBRICON_CIM_MODEL.md."
        ),
    ),
}


def get_preset(name: str) -> DatapathPreset:
    key = str(name).strip().lower()
    if key not in PRESETS:
        raise KeyError(
            f"Unknown datapath preset {name!r}; available: {sorted(PRESETS)}"
        )
    return PRESETS[key]


def apply_preset(config: Dict[str, Any], name: Optional[str] = None) -> Dict[str, Any]:
    """Overlay a datapath preset onto a loaded configuration in place.

    Explicit user overrides already present in ``config['datapath']`` win over
    the preset values so a single preset can still be tuned per experiment.
    """

    section = config.setdefault("datapath", {})
    key = name if name is not None else section.get("preset", "absmx")
    preset = get_preset(key)
    section["preset"] = str(key).strip().lower()
    section["resolved_name"] = preset.name
    section["description"] = preset.description
    section["provenance"] = preset.provenance

    def take(field: str, value: Any) -> Any:
        override = section.get(field)
        return value if override is None else override

    macro_energy = float(take("macro_energy_fj", preset.macro_energy_fj))
    clocks = float(take("macro_clocks_per_digit", preset.macro_clocks_per_digit))
    enable_admission = bool(take("enable_admission", preset.enable_admission))
    refund = float(take("adc_skip_saving_fj_per_block", preset.adc_skip_saving_fj_per_block))
    charge_controller = bool(take("charge_controller", preset.charge_controller))

    section["macro_energy_fj"] = macro_energy
    section["macro_clocks_per_digit"] = clocks
    section["enable_admission"] = enable_admission
    section["adc_skip_saving_fj_per_block"] = refund
    section["charge_controller"] = charge_controller

    config["energy"]["macro_baseline_fj"] = macro_energy
    config["energy"]["adc_skip_saving_fj_per_block"] = refund
    if not charge_controller:
        config["energy"]["mx_controller_fj_per_chip_wave"] = 0.0
    if not enable_admission:
        # No admission controller: every block is executed.
        config["policy"]["trace_csv"] = None
        config["policy"]["admission_rule"] = "threshold"
        config["policy"]["default_modes"] = [
            {"precision_bits": 8, "digit_bits": 4, "fraction": 1.0}
        ]
        config["policy"]["overrides"] = {}
        config["accuracy"]["policy_mode"] = "default_precision"
    return config
