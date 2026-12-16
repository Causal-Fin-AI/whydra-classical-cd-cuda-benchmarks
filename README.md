# Whydra CUDA benchmarks for classical causal discovery

## Benchmark results

[Download the benchmark reproduction package](https://github.com/Causal-Fin-AI/whydra-classical-cd-cuda-benchmarks/releases/download/cuda-benchmark-evidence-20261208/whydra-benchmark-reproduction.zip), extract it and open `tables/generated/paper-tables.html` for **Table II (runtime)** and **Table III (peak memory)**. The package covers both CPU and GPU.

From the extracted directory, rebuild both tables offline with Python 3.9+ (`python3` on some systems).

```sh
python tables/build_tables.py --out regenerated
```

Open `regenerated/paper-tables.html`. To verify a measured cell, look up its median and worker count in `regenerated/paper-cells.csv`. Filter `tables/runs.csv` by device, algorithm, library ID (e.g. `whydra`), nodes and workers. The `asset`, `source` and `setting_id` columns identify the original records. See `tables/README.md` to rebuild from the raw archives.

## GPU setup for the paper

We used **one mixed graph at each of 10, 50, 100, 150, 250 and 500 nodes**. SCMGen 0.10.0 sampled 10,000 fully observed rows per graph from a linear Gaussian model. Each graph combines Erdős–Rényi, scale-free, block, layered and copying regions, with added causal motifs and bounded node degrees. We fixed the graph seed at 0 and scheduled five fits per setting (seeds 0–4) on the same observations. We used Fisher–Z tests at α = 0.05. Whydra and Andrey used unrestricted conditioning depth. [cuPC-S](baseline_impl/cupc/README.md) supports conditioning through order 14.

The GPU runs used one NVIDIA GeForce RTX 5090 on Windows build 26300, 64-bit Python 3.11, CUDA Toolkit 12.8 and PyTorch 2.11.0+cu128. Each fit used one logical CPU and a fresh process.

| Paper result | GPU measurement |
| --- | --- |
| Table II, seconds | Run one warm-up, then time the target fit. Report the median of five warmed fits, excluding startup, imports, CUDA initialization and file I/O. |
| Table III, MiB | At 100 and 500 nodes, report the median peak process-tree RSS. Parentheses show peak PyTorch GPU allocation where available. |

Gray entries flag a directed cycle in at least one fit. We treat the 250-node GPU RAI setting as TMO.

### Benchmark input data

The paired CUDA archive contains the inputs used for the GPU runs. Inside `historical-cuda-and-cupc-checkpoint.zip`, open `original/mixed-paper-inputs/`. Its `manifest.json` identifies all six datasets and their file checksums. The individual datasets are under `cases/scaling_mixed_n<N>_seed0/`, where `<N>` is the number of nodes. [Download the paired CUDA archive](https://github.com/Causal-Fin-AI/whydra-classical-cd-cuda-benchmarks/releases/download/cuda-benchmark-evidence-20261208/historical-cuda-and-cupc-checkpoint.zip)

In each case folder, `data.npy` and `data.csv` are the observations, `column-order.npy` records their variable order, and `adjacency.npy` is the generating DAG. The `truth_cpdag.json` and `truth_pag.json` files contain the reference graphs. The generator settings and serialized model are in `recipe.json` and `scm.json`.

The CPU and CUDA inputs have identical generating graphs and column order at all six sizes. At 150 and 250 nodes, the saved observation matrices differ by at most 1.1 × 10⁻¹⁴. Use the files from the corresponding release to reproduce each run. [CPU results release](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/releases/tag/riki-rai-v021-tables-2-4-2026-12-08) · [Input provenance](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/issues/7#issuecomment-7345041883)

### Rerun the GPU fits

Place `historical-cuda-and-cupc-checkpoint.zip` beside `stage_mixed_inputs.py` in the extracted reproduction package. From that directory, verify and stage the six datasets once.

```powershell
python stage_mixed_inputs.py historical-cuda-and-cupc-checkpoint.zip --out mixed-paper-inputs
```

Continue at **step 2** of **Rerun the fits on a Windows GPU worker** in the package’s `README.md` for the [release downloads](https://github.com/Causal-Fin-AI/whydra-classical-cd-cuda-benchmarks/releases/tag/cuda-benchmark-evidence-20261208) and environment setup. Pass the staged `mixed-paper-inputs` directory to `--data` for each run.

| Table II rows | Runner and source |
| --- | --- |
| Whydra 0.2.0 and Andrey 0.14.0, PC and FCI | Follow `code/README.md` in the checkpoint. Run `matched_timing.py` and use the `warm/` results. |
| cuPC, PC | Follow `new/README.md` in the checkpoint. Run `matched_timing.py --cupc-full` for our Windows adaptation of cuPC-S with pcalg CPU orientation. |
| Whydra 0.2.1, RAI | Use `rai_only.py` from `whydra-0.2.1-cuda-rai-results.zip` with the [pinned GPU runner](https://github.com/Causal-Fin-AI/whydra-classical-cd-cuda-benchmarks/tree/c2e6e4c2c1b7f39287cc6e52ab7320439e59f367) in a separate directory. |

## Optional launches

The examples below produce separate reports. For the paper’s Tables II and III, use the [benchmark reproduction package](#benchmark-results).

<details>
<summary>Stage inputs and run the initial sweep or compare cold and warmed fits</summary>

[Initial mixed-graph sweep](studies/2026-12-02-mixed-rtx5090/results.md) · [Paired cold and warmed study](studies/2026-12-03-paired-rtx5090/results.md) · [Independent review](studies/2026-12-03-paired-rtx5090/review/README.md)

[Study tables and selection rules](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/issues/7#issuecomment-7257306550) · [Whydra CUDA source](https://github.com/sb-ai-lab/Whydra/tree/23e8ca00eb285bac531d515103ef453ba7ef9ce8) · [cuPC-S source](baseline_impl/cupc/README.md)

### Stage inputs for the optional sweeps

The [six-size input manifest](setup/paper-input-manifest.json) pins the files described in [Benchmark input data](#benchmark-input-data).

On a workstation with Python 3.11+ and GitHub CLI access to the private study repositories, run these commands from this checkout. The first bundle contains the pinned discovery and scoring sources and the layered pilot data required by setup. The second contains the paper inputs. [CUDA input release and checksum](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks/releases/tag/mixed-paper-inputs-v1)

```sh
python setup/stage_inputs.py bundle --output inputs.zip --cache download-cache
gh release download mixed-paper-inputs-v1 --repo Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks --pattern mixed-paper-inputs.zip
```

Copy the checkout and both ZIPs to the worker. From the worker's checkout root, install the bundles. Installation verifies every dataset and truth file, including the CSV twins rebuilt from float64 observations. The same paper bundle works offline. The staging CLI also supports generation from the original archives. [Staging and replay commands](setup/stage_paper_inputs.py)

```powershell
python setup/stage_inputs.py install --bundle inputs.zip --root .
python setup/stage_paper_inputs.py install --bundle mixed-paper-inputs.zip --output mixed-paper-inputs
```

### Run the initial sweep

Use native 64-bit CPython 3.11, Visual Studio 2022 Build Tools with x64 C++ support, and an NVIDIA driver compatible with CUDA 12.8. The benchmark used Python 3.11.17, PyTorch 2.11.0+cu128, CUDA Toolkit 12.8.1, MSVC 14.44 and compute capability 12.0. The preparer installs workspace-local toolchains, builds Whydra and cuPC-S, and records the environments in `interpreters.json` and `setup-receipts/`. [Setup script](setup/prepare_windows.py) · [Toolchain and binary hashes](studies/2026-12-02-eighonet/setup.json)

```powershell
python setup/prepare_windows.py --root . --only whydra cupc metrics tetrad andrey-cuda
.\venvs\whydra\Scripts\python.exe -u run_paper.py
python paper_tables.py --study paper-sweep --output paper-sweep/tables.md
```

A matching CUDA-enabled PyTorch installation in a notebook kernel can be reused with `--inherit-torch`. On a prepared workspace, the notebook can launch the initial sweep and inspect its progress. Run the same coordinator command to resume. Use `run_paper.py --wait-for-layered` to queue behind an active layered pilot, or `run_paper.py --whydra-only` for the Whydra full-graph portion. [Study notebook](eighonet.ipynb) · [Sweep coordinator](run_paper.py)

The initial plan has 150 full-graph slots (five implementation/algorithm pairs × six datasets × five fit seeds) and 30 paired skeleton comparisons. Each full fit has a 30-minute deadline. A configuration that records a timeout becomes eligible for the three-hour retry series. Within a phase, a seed-0 timeout skips the remaining seeds of the configuration. The retry policy can infer a timeout from an earlier measured one at the same or smaller size and records its source. [Sweep and retry policy](run_size_sweep.py)

### Compare the first fit with a warmed fit

The paired results table gives both timings at 10, 50, 100, 150, 250 and 500 nodes. [Paired results and graph audits](studies/2026-12-03-paired-rtx5090/results.md) · [Raw receipts and GPU utilization traces](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks/releases/tag/paired-mixed-rtx5090-20261203)

The paired study runs the six frozen datasets, in their stored column order, once per timing mode and fit seed. Each measurement gets a fresh worker on the same GPU. In **cold** mode the target is the first fit after imports, device initialization and binary loading. In **warm** mode the worker first fits the same algorithm once on the frozen 10-node, 10,000-row graph with seed 0. It discards that output and resets the seed before timing the target. At 10 nodes the warm-up and the target use the same observations.

The clock starts with loaded observations and includes the input copy, library-specific input preparation, discovery, copying the result to host memory, and GPU synchronization. A full graph includes orientation. A PC skeleton stops with the undirected adjacency matrix. Both modes use the same clock within each comparison. Structural validation, scoring and writing results happen afterwards.

The paired coordinator checks device utilization before each full-graph worker or skeleton pair. It records GPU activity attributable to other processes during the trial, then checks the device again after the worker exits. A trial that fails these checks is stored separately and repeated after the GPU settles. The `gpu-isolation/` directory contains the policy, sample traces and decisions. These checks occur outside the fit timer. [Device utilization checks](runner_impl/gpu_isolation.py)

On the prepared Windows worker, run the paired coordinator in a new output directory. Running the same command again resumes the existing study.

```powershell
.\venvs\whydra\Scripts\python.exe -u matched_timing.py --root . --data mixed-paper-inputs --output matched-sweep --cpu 2
python paired_tables.py --study matched-sweep --output matched-sweep/tables.md
```

The output contains the coordinator status and separate `cold/` and `warm/` trees with the per-fit receipts, returned graphs, scores, policy decisions and paired skeleton results. To render a table while work is in progress, pass `--interim` to the table command. [Paired study coordinator](matched_timing.py) · [Paired table renderer](paired_tables.py)

### Inspect the sweep outputs

Use `paper-sweep/queue-status.json` for progress, `results/` and `retries/` for per-fit records, `metrics/` and `retry-metrics/` for scores, and `skeleton/` for paired skeletons. The [sweep renderer](paper_tables.py) numbers its own tables 2 (timings), 3 (structural validity) and 4 (memory).

The scorer uses the classical 27-row metric specification, including skeleton and endpoint errors, ancestry, scalar SID, runtime, memory and reliability. Quality summaries report coverage for eligible audited outputs and their validated references. The skeleton-only rows use adjacency metrics. [Metric definitions and audit rules](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/blob/8932128f9155a799584cbf5709a716b81766e0ed/benchmarking/synthetic/README.md#interpret-collected-metrics) · [Metrics v0.3.0 source](https://github.com/Causal-Fin-AI/whydra-benchmark-metrics/tree/33b0cedae10ad0df168f867ac66d68d7a4f25108)

</details>

### Optional layered pilot

Install `inputs.zip` using the first installation command in [the optional setup](#stage-inputs-for-the-optional-sweeps). Prepare all reference environments, including R 4.5.2, then run the pilot. [Classical layered study](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/tree/8932128f9155a799584cbf5709a716b81766e0ed/benchmarking/synthetic/cluster_layered) · [Historical CUDA study](https://github.com/Causal-Fin-AI/Whydra/blob/muxas/cuda_dev_bench/bench_results_scmgen/final_report.md)

```powershell
python setup/prepare_windows.py --root .
.\venvs\whydra\Scripts\python.exe -u run_study.py
python snapshot_report.py .
```

The driver runs the seed-0 pilot first, then the five paired skeleton comparisons and the remaining full-graph fits. It refreshes the full metrics before the long pcalg FCI phase and after the last fit. Calling the driver again resumes the same run. After an environment repair, use `run_study.py --retry-libraries tetrad --retry-skeletons` to replay the named reference's failures and incomplete skeleton pairs. Previous attempts are archived in the run directory.

The layered queue writes `queue-status.json`, `results/progress.json`, the full-graph receipts under `results/settings/`, skeleton comparisons under `results/skeleton/` and scores under `metrics/`. The layered seed-0 causal-learn FCI fit reproduced the reference value of **163 ancestry errors**. [Frozen layered dataset release](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/releases/tag/classical-cpu-2026-11)

## License

Original benchmark code and documentation are licensed under [Apache 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md).
