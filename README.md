# ROSS: Reliable Optimized Synchronization Scheduler

This repository implements a federated learning simulator with a centralized coordinator, client workers, reliability-aware synchronization, and baseline client-selection policies. The main proposed method is **ROSS (Reliable Optimized Synchronization Scheduler)**.

ROSS is a reliability-aware subset synchronization scheduler for federated learning under correlated failures. It jointly optimizes reliability, correlated-failure robustness, information diversity, future coverage, and scalable subset selection.

---

## System Architecture

- **Server**: Coordinates training rounds, performs client selection, aggregates updates, evaluates models, and logs fairness/overhead metrics.
- **Clients**: Register with the server, maintain local datasets, execute local training, and return updates.
- **Communication**: Implemented via REST endpoints using Flask.
- **Deployment**: Server and clients run in isolated Docker containers.

---

## Selectors

Use `SELECTOR_MODE` or `--selector`/`--metadata_mode` options in experiment scripts where available. User-facing selector names are:

- `random` / **Random**: random client sampling.
- `fedavg_random` / **FedAvg-Random**: standard FedAvg-style random sampling.
- `psp_baseline` / **PSP-Baseline**: legacy probabilistic synchronization participant sampling.
- `oort` / **Oort**: individual utility-based selection.
- `fedrank` / **FedRank**: placeholder interface for learning-based ranking integration.
- `tifl` / **TiFL**: placeholder interface for system-tier/speed-aware integration.
- `ross_base` / **ROSS-Base**: reliability-only ROSS ablation.
- `ross` / **ROSS**: full reliability-aware subset optimization.

Deprecated aliases remain for backward compatibility and print a warning: `awpsp -> ross_base`, `subset_awpsp -> ross`, and `psp -> psp_baseline`.

Existing methods:

- Random/FedAvg randomly sample clients.
- Oort ranks clients by individual utility.
- FedRank learns an individual ranking policy.
- TiFL selects clients based on system speed/tiers.
- PSP-Baseline randomly samples synchronization participants.

ROSS differs because it optimizes the selected subset, not independent client scores.

> Existing methods ask: “Which clients are best individually?”
> ROSS asks: “Which subset gives the most reliable, diverse, and future-valuable learning signal?”

### ROSS scoring

ROSS filters failed/unavailable clients, computes lightweight reliability scores, keeps a configurable top-M candidate pool, and greedily constructs a subset. At each step:

```text
score(i | S) =
    alpha * reliability(i)
  + beta  * information_diversity(i, S)
  + gamma * future_coverage(i)
  + delta * freshness(i)
  - lambda_corr * correlation_risk(i, S)
```

Configuration variables include `ROSS_ALPHA`, `ROSS_BETA`, `ROSS_GAMMA`, `ROSS_DELTA`, `ROSS_LAMBDA_CORR`, `ROSS_W_EMBEDDING`, `ROSS_W_GRADIENT`, `ROSS_PREFILTER_MULTIPLIER`, `ROSS_PREFILTER_MIN`, and `SUBSET_CANDIDATE_POOL_SIZE`.

Ablation switches include `DISABLE_EMBEDDING_DIVERSITY=1`, `DISABLE_GRADIENT_NOVELTY=1`, `DISABLE_FUTURE_COVERAGE=1`, `DISABLE_SUBSET_GREEDY=1`, `DISABLE_CORRELATION_PENALTY=1`, and `DISABLE_FRESHNESS=1`.


---

## How to Run

Build the server and client images:

```bash
docker build -t cpp-server ./server
docker build -t cpp-client ./client
```

Start the server:

```bash
docker run --rm -p 8080:8080 --name cpp-server cpp-server
```


Start clients with unique device IDs/ports:

```bash
docker run --rm --network host cpp-client --device_id h0 --port 5000 --server_ip <SERVER_IP>
docker run --rm --network host cpp-client --device_id h1 --port 5001 --server_ip <SERVER_IP>
```

---

## Responding to Systems Reviewer Concerns

### Runtime overhead

Runtime instrumentation writes `results/ross_system_overhead.csv` and a JSONL sibling. Each row records scheduler runtime, subset optimization runtime, availability/recovery/correlation update runtime, embedding/gradient/future-coverage runtime, DHT lookup/update runtime, memory-oriented scheduler statistics where available, and total round timing.


### Communication overhead

Communication instrumentation writes `results/ross_communication_overhead.csv` with metadata bytes, model bytes, and metadata/model byte ratio.

### DHT role and ablation

The current metadata layer is a **prototype DHT-style overlay**. Metadata is stored in-process at the server, but protocol events are logged as DHT-like operations: node join, node leave, metadata publish, metadata lookup, TTL expiration, stale metadata detection, neighbor set size, number of DHT messages per round, and metadata consistency delay. It assumes a trusted coordinator clock, in-memory metadata, and configurable neighbor-set size rather than full distributed routing.

Use `--metadata_mode centralized`, `--metadata_mode dht`, or `--metadata_mode no_metadata`. The ROSS artifact output is `results/ross_ablation.csv` or `results/ross_vs_baselines.csv` depending on the experiment.

### Realistic correlated-failure models

Failure models are selectable via `--failure_model independent|trace|regional|bimodal|topology` and are summarized in `results/ross_failure_models.csv`.

### Group fairness and suppression risk

Because ROSS may downweight correlated clients, group fairness tracking records per-group selection rate, successful participation rate, label coverage, loss, correlation penalty, and maximum consecutive under-selection rounds. Use `--min_group_participation_rate FLOAT` for a soft lower-bound mitigation. Output: `results/ross_group_fairness.csv`.

### Scheduler scalability

Run:

```bash
python scripts/benchmark_scheduler_scalability.py


It evaluates `N = 100, 300, 1000, 3000, 10000` and `K = 10, 30, 100`, logging runtime, memory, metadata lookups, similarity computations, candidate pool size M, and expected `O(N log N + K*M)` behavior to `results/ross_scalability.csv`.

---

### Publication visualizations

Run `python visualizations.py --results_dir results --plots_dir plots` to generate more than 30 publication-style ML and systems figures as both PNG and PDF. The script covers accuracy, convergence, synchronization latency, failed selections, coverage/fairness metrics, ablations, failure models, group fairness, scheduler scalability, runtime overhead, communication overhead, metadata/model ratio, candidate-pool size, and similarity computations.

### Why ROSS is different from Oort and FedRank

Oort and FedRank estimate or learn individual client rankings. TiFL focuses on system-speed tiers. PSP-Baseline randomly samples synchronization participants. **ROSS is a reliability-aware subset synchronization scheduler that selects a group of clients jointly maximizing robustness, information diversity, and future coverage.**


---

## License

This project is provided for research and academic use.

```

