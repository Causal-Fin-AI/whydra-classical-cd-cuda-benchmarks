# Whydra classical CI benchmarks on CUDA

CI stands for conditional independence. This study compares Whydra’s CUDA implementations of PC-stable, FCI-stable and experimental RAI against existing libraries on the five frozen SCMGen datasets from the current [classical benchmark study](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/tree/8932128f9155a799584cbf5709a716b81766e0ed). The first run used an NVIDIA GeForce RTX 5090 on native Windows through EighonetMCP.

## Experiment

Each layered graph has 100 observed variables and 10,000 rows. The graph seeds are 0–4. Every full fit uses the reference Fisher–Z settings (α = 0.05, unrestricted conditioning depth), repeat seed 0, one worker, single-threaded BLAS and a 30-minute process deadline. Each fit runs in a fresh process. The full-graph plan contains 80 fits.

| Algorithm | Whydra | External full-graph references |
| --- | --- | --- |
| PC-stable | CUDA and CPU | causal-learn, pgmpy, gCastle, Andrey, Tetrad, pcalg and bnlearn (R) |
| FCI-stable | CUDA and CPU | causal-learn, Tetrad and pcalg |
| RAI | CUDA and CPU | The classical study has no external RAI reference |

The full-graph references use their CPU implementations. A separate GPU-to-GPU experiment compares the PC skeleton stage of Whydra and cuPC-S on all five inputs. It records both graphs, timing, eight adjacency metrics, edge differences and whether cuPC reached its maximum supported conditioning order of 14. cuPC-S produces an undirected skeleton. Its timing excludes the orientation work measured in full PC fits. [Historical CUDA study](https://github.com/Causal-Fin-AI/Whydra/blob/muxas/cuda_dev_bench/bench_results_scmgen/final_report.md) · [cuPC source and license](baseline_impl/cupc/README.md)

## Stage the frozen inputs

On a workstation with Python 3.11+ and GitHub CLI access to the private benchmark, release and metrics repositories, run these commands from this checkout.

```sh
python setup/stage_inputs.py bundle --output inputs.zip --cache download-cache
```

Copy the checkout and `inputs.zip` to the Windows worker. From the worker’s checkout root run the following command. The installer verifies the source archives, the frozen manifest and each dataset file. The same bundle can be reused on another worker. [Source revisions and archive hashes](setup/stage_inputs.py)

```powershell
python setup/stage_inputs.py install --bundle inputs.zip --root .
```

## Prepare and launch on Windows

Use native 64-bit CPython 3.11, Visual Studio 2022 Build Tools with x64 C++ support, and an NVIDIA driver compatible with CUDA 12.8. The observed Eighonet configuration used Python 3.11.17, PyTorch 2.11.0+cu128, CUDA Toolkit 12.8.1 (nvcc 12.8.93), MSVC 14.44 and compute capability 12.0. The setup downloads a workspace-local CUDA toolkit, Java 21 and R 4.5.2, builds the Whydra and cuPC extensions, and configures the reference environments.

```powershell
python setup/prepare_windows.py --root .
.\venvs\whydra\Scripts\python.exe -u run_study.py
```

For an Eighonet Jupyter kernel that already has the matching PyTorch installation, run setup with the kernel’s Python and add `--inherit-torch`. An initialized workspace can launch and inspect the queue through [the Eighonet notebook](eighonet.ipynb). The supervisor reads `interpreters.json`, so moving the workspace requires preparing its environments again. Setup records build and package information in `setup-receipts/`.

The driver runs the seed-0 pilot first, then the five paired skeleton comparisons and the remaining full-graph fits. It refreshes the full metrics before the long pcalg FCI phase and after the last fit. Calling the driver again resumes the same run. After an environment repair, for example, use `run_study.py --retry-libraries tetrad --retry-skeletons` to replay the named reference’s failures and incomplete skeleton pairs. Previous attempts are archived in the run directory.

## Read the results

| File | Contents |
| --- | --- |
| `queue-status.json`, `results/progress.json` | Active phase, setting, completion counts and worker status |
| `results/settings/<setting>/record.json` | Resolved options, native backend evidence, graph hash, resource samples, failures and timings |
| `results/skeleton/<case>/comparison.json` | Paired Whydra and cuPC-S skeleton outputs, runtime, edge agreement and quality |
| `metrics/metrics.csv`, `metrics/metrics.json` | Classical quality and resource metrics, graph audits, coverage and reasons for missing scores |
| `metrics/scaling.csv` | Eligible worker-count comparisons. The CUDA study fixes worker count at one. |

Run `python snapshot_report.py .` to summarize the latest collection. The report lists successful returns and audited graph counts separately. The classical collector and metrics v0.3.0 cover the reference specification’s 27 rows, including scalar SID for CPDAGs and PAGs. Whydra CUDA fit time includes model construction, data copy, discovery and GPU synchronization. CUDA context initialization and kernel preload precede the fit timer. End-to-end time includes process startup. Whydra also records search counters and allocator peaks. Windows supplies RSS, and WDDM may withhold process-level GPU memory. The collector records availability per measure. [Classical metric definitions and validity rules](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/blob/8932128f9155a799584cbf5709a716b81766e0ed/benchmarking/synthetic/README.md#interpret-collected-metrics)

For a reproducibility check, inspect the frozen seed-0 causal-learn FCI row for `ancestry_errors`. The reference value is **163**, which the Eighonet run reproduced. CPU timings here use the same Windows host as Whydra CUDA. The classical publication used Linux containers and also measured CPU worker-count scaling. [Observed Eighonet environment and binary hashes](studies/2026-12-02-eighonet/setup.json)

## Pinned sources

- [Whydra v0.2.0](https://github.com/sb-ai-lab/Whydra/tree/23e8ca00eb285bac531d515103ef453ba7ef9ce8)
- [Classical runner and frozen study recipe](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/tree/8932128f9155a799584cbf5709a716b81766e0ed/benchmarking/synthetic/cluster_layered)
- [Classical frozen datasets release](https://github.com/Causal-Fin-AI/whydra-classical-benchmarks/releases/tag/classical-cpu-2026-11)
- [Whydra benchmark metrics v0.3.0](https://github.com/Causal-Fin-AI/whydra-benchmark-metrics/tree/33b0cedae10ad0df168f867ac66d68d7a4f25108)
- [cuPC-S source](https://github.com/LIS-Laboratory/cupc/tree/8ed927c72e45fc20cc9f3956dcfa2d6ffa200316)
