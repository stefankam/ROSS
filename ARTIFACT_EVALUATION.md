# Artifact Evaluation Checklist

This checklist summarizes commands for reproducing ROSS artifacts. ROSS is the main method; ROSS-Base is the reliability-only ablation; PSP-Baseline is the legacy random synchronization baseline.

## ROSS vs baselines

```bash
python server/experiment_suite.py --metadata_mode dht --failure_model trace
# Output: results/ross_vs_baselines.csv (or per-run logs under experiment_runs/)
```

Selectors exposed by the experiment registry: `random`, `fedavg_random`, `psp_baseline`, `oort`, `fedrank`, `tifl`, `ross_base`, and `ross`. FedRank and TiFL are placeholder interfaces unless external implementations are integrated.

## ROSS ablations

```bash
SELECTOR_MODE=ross DISABLE_EMBEDDING_DIVERSITY=1 python server/experiment_suite.py
SELECTOR_MODE=ross DISABLE_GRADIENT_NOVELTY=1 python server/experiment_suite.py
SELECTOR_MODE=ross DISABLE_FUTURE_COVERAGE=1 python server/experiment_suite.py
SELECTOR_MODE=ross DISABLE_CORRELATION_PENALTY=1 python server/experiment_suite.py
SELECTOR_MODE=ross DISABLE_FRESHNESS=1 python server/experiment_suite.py
SELECTOR_MODE=ross DISABLE_SUBSET_GREEDY=1 python server/experiment_suite.py
python scripts/generate_optional_experiment_tables.py
# Output: results/ross_ablation.csv
```

## System overhead

```bash
RESULTS_DIR=results SELECTOR_MODE=ross python server/main_server.py
# Output: results/ross_system_overhead.csv and results/ross_system_overhead.jsonl
```

## Communication overhead

```bash
RESULTS_DIR=results SELECTOR_MODE=ross python server/main_server.py
# Output: results/ross_communication_overhead.csv and results/ross_communication_overhead.jsonl
```

## DHT vs centralized metadata

```bash
python server/experiment_suite.py --metadata_mode centralized --failure_model trace
python server/experiment_suite.py --metadata_mode dht --failure_model trace
python scripts/generate_optional_experiment_tables.py
# Output: results/ross_ablation.csv
```

## Failure model comparison

```bash
for model in independent trace regional bimodal topology; do
  python server/experiment_suite.py --failure_model $model --metadata_mode dht
done
python scripts/generate_optional_experiment_tables.py
# Output: results/ross_failure_models.csv
```

## Group fairness safety

```bash
python server/experiment_suite.py --group_fairness_tracking true --min_group_participation_rate 0.05 --metadata_mode dht
python scripts/generate_optional_experiment_tables.py
# Output: results/ross_group_fairness.csv
```

## Scheduler scalability

```bash
python scripts/benchmark_scheduler_scalability.py
# Outputs: results/ross_scalability.csv and plots/ross_scalability.png
```

## Running example

```bash
python scripts/generate_running_example.py
# Outputs: results/running_example.csv, results/running_example_summary.txt,
# plots/ross_accuracy.png, plots/ross_fairness.png
```

## Plot generation

```bash
python scripts/generate_reviewer_plots.py
python visualizations.py --results_dir results --plots_dir plots
# visualizations.py creates 30+ ML/systems figures as both PNG and PDF,
# including ross_accuracy, ross_overhead, ross_scalability, ross_ablation,
# ross_failure_models, group-fairness, and communication-overhead figures.
```
