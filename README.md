# absMX evaluation

Source code, configurations, and experimental outputs for the IEEE IoT-J revision.

## Results

| Experiment | Files |
| --- | --- |
| EFDA admission and paired energy, 120 cases across five models | [Energy CSV](results/epsilon_energy/01_efda_energy.csv), [counts](results/epsilon_energy/admission_counts.jsonl) |
| Continuation PPL, 72 cases across three OPT models | [PPL CSV](results/epsilon_energy/01_efda_ppl_by_length.csv), [checkpoints](results/epsilon_energy/ppl), [validation](results/epsilon_energy/sweep_status.json) |
| Original FFN-only precision, 54 distinct checkpoints | [ε sweep](results/old_scope_precision/01_efda.csv), [stream-length sweep](results/old_scope_precision/02_stream.csv) |
| System energy and attention cost | [System efficiency](results/revision/04_energy_efficiency.csv), [energy breakdown](results/revision/06_energy_breakdown.csv), [attention traffic and compute](results/revision/attention_compute_traffic_increase.csv) |
| Submitted Table II | [Transcribed tables](results/submitted_table_ii) |
| Inputs, environment, and calibration provenance | [Provenance](results/revision/provenance), [preparation records](results/revision_preparation), [delivery validation](results/revision/delivery_validation.json) |

Energy figures use the on-chip accounting boundary. Off-chip transfer volumes are reported separately. The incremental ablation is on hold pending matched Hybrid calibration. The original proxy calculation is in `results/revision/05_incremental.csv`; the partial recalculation is in `results/epsilon_energy/ablation/`. The `07_table_ii*.csv` files in `results/revision/` and the per-model folders there are archived trial outputs. The submitted Table II values are in `results/submitted_table_ii/`.

## Source and execution

- [Current simulator](simulator), [experiment scripts](scripts/current), [configurations](configs), and [original FFN-only backend](legacy/old_scope/simulator).
- The continuation PPL sweep uses `scripts/current/run_old_scope_length_sweep.py`. Run it from the repository root. Set `ABSMX_MODEL_ROOT` to the parent directory of the local model checkpoints if they are outside `/data/models`.
- The original fixed-window precision sweep uses `scripts/current/run_old_scope_precision.py`. Set `ABSMX_INPUT_ROOT` if the separately supplied LAMBADA inputs are outside `/data/absmx_inputs`.
- The admission sweep uses `results/revision_preparation/benchmark_admission_energy.py` with `PYTHONPATH=simulator:scripts/current`. Use `scripts/current/collect_attention_energy.py` to convert counts into energy tables.
- The experiment logs record the original server paths. The helper scripts under `results/epsilon_energy/` retain the scheduling and GitHub sync setup from that server.

The runs used Python 3.10, PyTorch 2.7.1 with CUDA 12.6, and Transformers 4.51.3. Model revisions and dataset sources are recorded in the [input notes](results/revision/provenance/input_sources.md). The inherited `SHA256SUMS.txt` records the input snapshot; [validation records](results/epsilon_energy/sweep_status.json) describe the completed follow-up run.
