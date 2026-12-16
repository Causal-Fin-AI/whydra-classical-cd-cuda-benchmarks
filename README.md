# Whydra CUDA benchmarks for classical causal discovery

## ICDE demo benchmark results

Start with the CUDA release for the paper's Tables II and III. The reproduction package contains the rendered tables, per-fit CSV, GPU timing plot, and scripts to regenerate the tables. The release lists the hardware and software setup, the frozen inputs, the run archives and their SHA-256 checksums. [CUDA benchmark release](https://github.com/Causal-Fin-AI/whydra-classical-cd-cuda-benchmarks/releases/tag/cuda-benchmark-evidence-20261208) · [Download the reproduction package](https://github.com/Causal-Fin-AI/whydra-classical-cd-cuda-benchmarks/releases/download/cuda-benchmark-evidence-20261208/whydra-icde-benchmark-reproduction.zip) · [CPU benchmark release](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/releases/tag/riki-rai-v021-tables-2-4-2026-12-08)

The `studies/` directory records the earlier CUDA protocols and their results. [Initial mixed-graph sweep](studies/2026-12-02-mixed-rtx5090/results.md) · [Paired cold and warmed study](studies/2026-12-03-paired-rtx5090/results.md) · [Independent review](studies/2026-12-03-paired-rtx5090/review/README.md)

Keep study summaries and input manifests in version control. Publish large run bundles, logs and datasets as release assets with checksums.

### ICDE demo input data

The benchmark uses six synthetic directed acyclic graphs (DAGs), one each at 10, 50, 100, 150, 250 and 500 nodes. Each DAG combines five regions generated with Erdős–Rényi, scale-free, block, layered and copying graph models. The recipe adds causal motifs and limits node degree. SCMGen 0.10.0 samples 10,000 rows from each fully observed graph. Each variable is a weighted sum of its parents plus Gaussian noise. Graph generation uses seed 0. Each benchmark setting schedules five fits with seeds 0–4 on the same saved observations.

The paired CUDA archive contains the inputs used for the GPU runs. Inside `historical-cuda-and-cupc-checkpoint.zip`, open `original/mixed-paper-inputs/`. Its `manifest.json` identifies all six datasets and their file checksums. The individual datasets are under `cases/scaling_mixed_n<N>_seed0/`, where `<N>` is the number of nodes. [Download the paired CUDA archive](https://github.com/Causal-Fin-AI/whydra-classical-cd-cuda-benchmarks/releases/download/cuda-benchmark-evidence-20261208/historical-cuda-and-cupc-checkpoint.zip)

In each case folder, `data.npy` and `data.csv` are the observations, `column-order.npy` records their variable order, and `adjacency.npy` is the generating DAG. The `truth_cpdag.json` and `truth_pag.json` files contain the reference graphs. The generator settings and serialized model are in `recipe.json` and `scm.json`.

The CPU and CUDA inputs have identical generating graphs and column order at all six sizes. At 150 and 250 nodes, the saved observation matrices differ by at most 1.1 × 10⁻¹⁴. Use the files from the corresponding release to reproduce each run. [CPU results release](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/releases/tag/riki-rai-v021-tables-2-4-2026-12-08) · [Input provenance](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/issues/7#issuecomment-7345041883)

## Benchmark protocols

This repository runs PC-stable, FCI-stable and experimental RAI on the **six mixed SCMGen graphs used for the Lotus paper tables**. The CUDA study measures one NVIDIA RTX 5090 on native Windows, with one host CPU worker per fit. Each graph has 10, 50, 100, 150, 250 or 500 variables and 10,000 observations. The graph seed is always 0. Fit seeds 0–4 repeat discovery on the same observations. [Original paper tables and selection rules](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/issues/7#issuecomment-7257306550)

| Comparison | Algorithms and output | Work measured |
| --- | --- | --- |
| Whydra v0.2.0 CUDA | PC and RAI return CPDAGs. FCI returns a PAG. | One complete search, including data copy, model construction and CUDA synchronization. The worker verifies CUDA search counters. |
| Andrey 0.14.0 CUDA | PC and FCI return full graphs. | Correlation runs on the GPU. Fisher–Z conditional-independence tests run on the CPU. The worker verifies the CUDA correlation dispatch. |
| Whydra CUDA and cuPC-S | Two PC-stable undirected skeletons per pair. | From loaded observations to the host skeleton. cuPC-S supports conditioning through order 14. The paired table reports timings, adjacency scores and edge agreement. |

Full-graph fits use Fisher–Z at α = 0.05, unrestricted conditioning depth, single-threaded BLAS and a fresh process. Whydra initializes CUDA and loads kernels before its fit timer. The end-to-end clock includes process startup. The Lotus CPU study used Linux containers, Whydra 0.1.0 and several worker counts. Its fastest CPU setting can vary by algorithm and size. [Lotus environment and CPU results](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/issues/7#issuecomment-7257306550) · [Whydra CUDA source](https://github.com/sb-ai-lab/Whydra/tree/23e8ca00eb285bac531d515103ef453ba7ef9ce8) · [cuPC-S source](baseline_impl/cupc/README.md)

## Stage the paper inputs

The [six-size input manifest](setup/paper-input-manifest.json) pins the files described in [ICDE demo input data](#icde-demo-input-data).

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

## Run the six-size CUDA study

Use native 64-bit CPython 3.11, Visual Studio 2022 Build Tools with x64 C++ support, and an NVIDIA driver compatible with CUDA 12.8. The Eighonet setup used Python 3.11.17, PyTorch 2.11.0+cu128, CUDA Toolkit 12.8.1, MSVC 14.44 and compute capability 12.0. The preparer installs workspace-local toolchains, builds Whydra and cuPC-S, and records the environments in `interpreters.json` and `setup-receipts/`. [Setup script](setup/prepare_windows.py) · [Eighonet toolchain and binary hashes](studies/2026-12-02-eighonet/setup.json)

```powershell
python setup/prepare_windows.py --root . --only whydra cupc metrics tetrad andrey-cuda
.\venvs\whydra\Scripts\python.exe -u run_paper.py
python paper_tables.py --study paper-sweep --output paper-sweep/tables.md
```

A matching CUDA-enabled PyTorch installation in an Eighonet kernel can be reused with `--inherit-torch`. On a prepared workspace, the notebook can launch the paper study and inspect its progress. Run the same coordinator command to resume. Use `run_paper.py --wait-for-layered` to queue behind an active layered pilot, or `run_paper.py --whydra-only` for the Whydra full-graph portion. [Eighonet notebook](eighonet.ipynb) · [Paper coordinator](run_paper.py)

The initial plan has 150 full-graph slots (five implementation/algorithm pairs × six datasets × five fit seeds) and 30 paired skeleton comparisons. Each full fit has a 30-minute deadline. A configuration that records a timeout becomes eligible for the three-hour retry series. Within a phase, a seed-0 timeout skips the remaining seeds of the configuration. The retry policy can infer a timeout from an earlier measured one at the same or smaller size and records its source. [Sweep and retry policy](run_size_sweep.py)

### Compare the first fit with a warmed fit

The Eighonet results table gives both timings at 10, 50, 100, 150, 250 and 500 nodes. [Paired results and graph audits](studies/2026-12-03-paired-rtx5090/results.md) · [Raw receipts and GPU utilization traces](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks/releases/tag/paired-mixed-rtx5090-20261203)

The paired study runs the six frozen datasets, in their stored column order, once per timing mode and fit seed. Each measurement gets a fresh worker on the same GPU. In **cold** mode the target is the first fit after imports, device initialization and binary loading. In **warm** mode the worker first fits the same algorithm once on the frozen 10-node, 10,000-row graph with seed 0. It discards that output and resets the seed before timing the target. At 10 nodes the warm-up and the target use the same observations.

The clock starts with loaded observations and includes the input copy, library-specific input preparation, discovery, copying the result to host memory, and GPU synchronization. A full graph includes orientation. A PC skeleton stops with the undirected adjacency matrix. Both modes use the same clock within each comparison. Structural validation, scoring and writing results happen afterwards.

On Eighonet the paired coordinator checks device utilization before each full-graph worker or skeleton pair. It records GPU activity attributable to other processes during the trial, then checks the device again after the worker exits. A trial that fails these checks is stored separately and repeated after the GPU settles. The `gpu-isolation/` directory contains the policy, sample traces and decisions. These checks occur outside the fit timer. [Device utilization checks](runner_impl/gpu_isolation.py)

On the prepared Windows worker, run the paired coordinator in a new output directory. Running the same command again resumes the existing study.

```powershell
.\venvs\whydra\Scripts\python.exe -u matched_timing.py --root . --data mixed-paper-inputs --output matched-sweep --cpu 2
python paired_tables.py --study matched-sweep --output matched-sweep/tables.md
```

The output contains the coordinator status and separate `cold/` and `warm/` trees with the per-fit receipts, returned graphs, scores, policy decisions and paired skeleton results. To render a table while work is in progress, pass `--interim` to the table command. [Paired study coordinator](matched_timing.py) · [Paired table renderer](paired_tables.py)

## Read the paper tables

`paper-sweep/queue-status.json` records the active phase. The `results/` and `retries/` subdirectories contain per-fit records, process traces, graph hashes and policy outcomes. `metrics/` and `retry-metrics/` contain the classical collector's CSV and JSON outputs. The `skeleton/` directory holds each paired skeleton comparison. Render the Markdown tables again after a scoring checkpoint to include new results. [Table renderer](paper_tables.py)

- **Table 2, fastest median fit.** For each algorithm, library and size, the median includes runner-accepted graph outputs with a recorded fit time. A three-hour outcome supersedes the corresponding initial outcome. The shortest configuration median wins, with smaller worker counts breaking ties. Parentheses show the requested worker count, which is 1 for the CUDA fits. A dagger (†) flags an independently rejected graph among the selected repeats, ? an unresolved audit and ‡ a provisional cell. TMO includes measured and policy-inferred timeouts, × means fits ran without an accepted graph, and — indicates no attempt or measurement.
- **Table 3, structural validity.** The denominator is all measured, non-timeout full-graph attempts from the initial and retry phases of this mixed-graph study. The numerator is runner-accepted outputs that passed the independent audit. The original Lotus table also pooled earlier layered CPU attempts.
- **Table 4, peak memory.** The 100- and 500-node columns summarize measured process-tree PSS, RSS and process-attributable GPU memory for the selected setting. Native Windows supplies RSS. Linux PSS is unavailable on Windows, and the WDDM driver may withhold process-level GPU memory. Whydra and Andrey also log their PyTorch allocator peaks in the fit record.

The scorer uses the classical 27-row metric specification, including skeleton and endpoint errors, ancestry, scalar SID, runtime, memory and reliability. Quality summaries report coverage for eligible audited outputs and their validated references. The skeleton-only rows use adjacency metrics. [Metric definitions and audit rules](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/blob/8932128f9155a799584cbf5709a716b81766e0ed/benchmarking/synthetic/README.md#interpret-collected-metrics) · [Metrics v0.3.0 source](https://github.com/Causal-Fin-AI/whydra-benchmark-metrics/tree/33b0cedae10ad0df168f867ac66d68d7a4f25108)

## Earlier five-graph layered pilot

The pilot uses five distinct 100-variable layered SCMGen graphs (graph seeds 0–4), each with 10,000 observations. The fit seed is 0. Its 80 full-graph fits compare Whydra CPU and CUDA with the classical CPU references. PC references are causal-learn, pgmpy, gCastle, Andrey, Tetrad, pcalg and bnlearn (R). FCI references are causal-learn, Tetrad and pcalg. Whydra supplies the RAI comparison. A separate pair runs Whydra and cuPC-S skeleton discovery on each graph. [Classical layered study](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/tree/8932128f9155a799584cbf5709a716b81766e0ed/benchmarking/synthetic/cluster_layered) · [Historical CUDA study](https://github.com/Causal-Fin-AI/Whydra/blob/muxas/cuda_dev_bench/bench_results_scmgen/final_report.md)

Install `inputs.zip` using the first installation command above. Prepare the full set of reference environments, including R 4.5.2, then use the pilot driver.

```powershell
python setup/prepare_windows.py --root .
.\venvs\whydra\Scripts\python.exe -u run_study.py
python snapshot_report.py .
```

The driver runs the seed-0 pilot first, then the five paired skeleton comparisons and the remaining full-graph fits. It refreshes the full metrics before the long pcalg FCI phase and after the last fit. Calling the driver again resumes the same run. After an environment repair, use `run_study.py --retry-libraries tetrad --retry-skeletons` to replay the named reference's failures and incomplete skeleton pairs. Previous attempts are archived in the run directory.

The layered queue writes `queue-status.json`, `results/progress.json`, the full-graph receipts under `results/settings/`, skeleton comparisons under `results/skeleton/` and scores under `metrics/`. The Eighonet layered seed-0 causal-learn FCI fit reproduced the reference value of **163 ancestry errors**. [Frozen layered dataset release](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/releases/tag/classical-cpu-2026-11)

## License

The original benchmark code and documentation in this repository are licensed under the [Apache License, Version 2.0](LICENSE). Third-party components retain their own licenses.

The bundled [cuPC-S source](baseline_impl/cupc/README.md) is licensed under the [GNU General Public License, version 3](baseline_impl/cupc/LICENSE).
