## CUDA fit times on the paper’s mixed graphs

**All six sizes measured. Initial phase complete.** At 16:27 UTC on 2 December, the 250-node Whydra RAI repeat with fit seed 0 was running under its three-hour limit. It started at 15:41:58 UTC, giving it until about 18:42 UTC (21:42 Istanbul time). Its first attempt reached the 30-minute limit. The benchmark skipped the remaining four initial repeats under the paper’s rule.

Of the 146 measured initial full-graph fits, 45 graphs passed the independent structural audit. Another 40 returned a timed graph that the audit rejected. The runner rejected 40 more graphs, 20 fits failed, and one timed out.

At 500 nodes, Whydra PC took 1.575 s and FCI took 2.823 s. All five outputs for each failed the full-graph audit. For the PC skeleton stage, cuPC-S and Whydra returned identical edges in all 30 comparisons. cuPC-S was faster at every size.

The downloadable checkpoint includes the per-fit receipts, graph audits, reference metrics and paired skeleton results. [Initial results archive](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks/releases/tag/mixed-rtx5090-20261202)

Each column is a graph size. Values are median full-algorithm fit times in seconds on an Eighonet RTX 5090 with one host CPU worker. The medians include 85 timed, runner-accepted repeats across the table. At this checkpoint, 5 of 150 full-graph slots still have outstanding fits or eligible retries.

| Algorithm | Library | 10 | 50 | 100 | 150 | 250 | 500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PC | Andrey (hybrid) | **0.3572** | **0.3558** | × | × | × | × |
| PC | Whydra CUDA | 0.7186 | 0.7454 | 0.753† | 0.7418† | 0.7599† | 1.575† |
| FCI | Andrey (hybrid) | **0.3355** | **0.3741** | × | × | 3.924† | 2.93† |
| FCI | Whydra CUDA | 0.7903 | 0.7641 | × | × | **2.863†** | **2.823†** |
| RAI | Whydra CUDA | 1.322 | × | × | × | TMO‡ | × |

**Bold** marks the fastest median where at least two implementations have timings for the same algorithm and size. **†** means a timed configuration returned at least one graph that failed the independent audit. **?** means an audit is unresolved. **‡** means more fits or retries are pending. **TMO** means all recorded outcomes timed out (measured or policy-inferred). **×** means fits ran without an accepted graph. **—** means no attempt or measurement is available.

Whydra runs CUDA search for PC, FCI and experimental RAI. Andrey 0.14.0 runs correlation on the GPU and Fisher–Z search on the CPU.

The seed-0 Whydra records report a directed cycle for 50-node RAI (an invalid CPDAG) and 100-node FCI (an invalid PAG).

### PC-stable skeleton only

Median seconds from loaded observations to the undirected graph in host memory, before edge orientation. cuPC-S supports conditioning through order 14. Parentheses here give successful repeats out of five when fewer than five contributed.

| Library | 10 | 50 | 100 | 150 | 250 | 500 |
| --- | --- | --- | --- | --- | --- | --- |
| cuPC-S | 0.09543 | 0.101 | 0.1355 | 0.1332 | 0.1781 | 0.2085 |
| Whydra CUDA | 0.3154 | 0.3314 | 0.3066 | 0.3288 | 0.3725 | 0.372 |

<details>
<summary>GPU graph validity, memory and accuracy</summary>

### Independent structural validity (Table 3)

The denominator includes measured, non-timeout attempts from both GPU phases. An unresolved graph has yet to receive a conclusive audit.

| Algorithm | Library | Audit passes / measured non-timeout attempts |
| --- | --- | --- |
| PC | Andrey (hybrid) | 33.3% (10/30) |
| PC | Whydra CUDA | 33.3% (10/30) |
| FCI | Andrey (hybrid) | 33.3% (10/30) |
| FCI | Whydra CUDA | 33.3% (10/30) |
| RAI | Whydra CUDA | 20.0% (5/25) |

### Peak memory (Table 4)

Median peak memory in MiB for accepted graphs at 100 and 500 nodes. Counts in parentheses give measured repeats. Windows exposes process-tree RSS. PSS is unavailable, and WDDM can withhold per-process GPU memory.

| Algorithm | Library | Nodes | PSS | RSS | GPU memory |
| --- | --- | --- | --- | --- | --- |
| PC | Andrey (hybrid) | 100 | — | — | — |
| PC | Andrey (hybrid) | 500 | — | — | — |
| PC | Whydra CUDA | 100 | — | 5088 (5) | — |
| PC | Whydra CUDA | 500 | — | 5244 (5) | — |
| FCI | Andrey (hybrid) | 100 | — | — | — |
| FCI | Andrey (hybrid) | 500 | — | 1203 (5) | — |
| FCI | Whydra CUDA | 100 | — | — | — |
| FCI | Whydra CUDA | 500 | — | 5280 (5) | — |
| RAI | Whydra CUDA | 100 | — | — | — |
| RAI | Whydra CUDA | 500 | — | — | — |

### Graph quality

Skeleton F1 measures adjacency accuracy. Endpoint SHD counts endpoint changes, and SIDWhydra measures intervention disagreement. Scores require an independently validated output and reference. Counts give available repeats.

| Algorithm | Library | Nodes | Skeleton F1 | Endpoint SHD | SIDWhydra |
| --- | --- | --- | --- | --- | --- |
| PC | Andrey (hybrid) | 10 | 0.8333 (5) | 30 (5) | 66 (5) |
| PC | Andrey (hybrid) | 50 | 0.8256 (5) | 92 (5) | 746 (5) |
| PC | Whydra CUDA | 10 | 0.8333 (5) | 30 (5) | 66 (5) |
| PC | Whydra CUDA | 50 | 0.8256 (5) | 90 (5) | 684 (5) |
| PC | Whydra CUDA | 100 | — | — | — |
| PC | Whydra CUDA | 150 | — | — | — |
| PC | Whydra CUDA | 250 | — | — | — |
| PC | Whydra CUDA | 500 | — | — | — |
| FCI | Andrey (hybrid) | 10 | 0.8235 (5) | 28 (5) | 44 (5) |
| FCI | Andrey (hybrid) | 50 | 0.8047 (5) | 110 (5) | 652 (5) |
| FCI | Andrey (hybrid) | 250 | — | — | — |
| FCI | Andrey (hybrid) | 500 | — | — | — |
| FCI | Whydra CUDA | 10 | 0.8235 (5) | 28 (5) | 44 (5) |
| FCI | Whydra CUDA | 50 | 0.8047 (5) | 110 (5) | 652 (5) |
| FCI | Whydra CUDA | 250 | — | — | — |
| FCI | Whydra CUDA | 500 | — | — | — |
| RAI | Whydra CUDA | 10 | 0.7692 (5) | 37 (5) | 64 (5) |

</details>

<details>
<summary>Published Lotus CPU results for all algorithms</summary>

The Lotus CPU table reports the fastest median in seconds for each library, algorithm and size. Parentheses give the selected worker count. Bold marks the fastest library for that algorithm and size. Lotus used two AMD EPYC 7763 CPUs, 128 physical cores, 256 logical CPUs, Linux containers and Whydra 0.1.0. Hardware, operating system, Whydra version and worker count differ from the GPU study. [Published Table 2 and CPU Tables 3–4](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/issues/7#issuecomment-7257306550)

| Algorithm | Library | 10 | 50 | 100 | 150 | 250 | 500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PC | Andrey | 0.1184 (16) | **0.1325 (16)** | × | × | × | × |
| PC | bnlearn (R) | 0.2412 (1) | 8.67 (12)† | 49.85 (32)† | 180.4 (32)† | 978.7 (32)† | 9209 (32)† |
| PC | causal-learn | 0.07585 (1) | 5.495 (1) | × | × | × | × |
| PC | gCastle | 0.9355 (1)† | × | × | × | × | TMO |
| PC | pcalg | 0.04767 (1)† | × | × | × | × | × |
| PC | pgmpy | 1.267 (1) | 78.99 (1)† | × | × | × | TMO |
| PC | Tetrad | 1.274 (16) | 2.406 (8) | 3.558 (32) | 5.248 (32)† | 9.199 (32)† | 32 (128)† |
| PC | WhyDRA | **0.02157 (2)** | 0.2074 (1) | **0.7098 (1)†** | **1.166 (32)†** | **2.773 (32)†** | **12.94 (32)†** |
| FCI | Andrey | 0.1232 (16) | **0.1684 (16)** | × | × | **4.968 (128)†** | **5.508 (32)†** |
| FCI | causal-learn | 0.106 (1) | 5.319 (1) | × | × | 345.2 (1)† | 842.9 (1)† |
| FCI | pcalg | 0.39 (2)† | TMO | TMO | TMO | TMO | × |
| FCI | Tetrad | 1.269 (16)† | 2.557 (8)† | **4.155 (32)†** | × | × | × |
| FCI | WhyDRA | **0.03454 (2)** | 0.4069 (1) | × | × | 76.99 (32)† | 123.7 (32)† |
| RAI | WhyDRA | **0.02189 (1)** | × | × | × | TMO | × |
| RFCI | pcalg | 0.05155 (1) | **0.2063 (1)†** | **0.5603 (1)†** | **2.061 (32)†** | **3.298 (32)†** | **8.436 (32)** |
| RFCI | Tetrad | 1.298 (16) | 2.385 (12) | 3.47 (32)† | 4.942 (128)† | 9.056 (32)† | 29.7 (32) |
| RFCI | WhyDRA | **0.02651 (16)** | 0.4769 (1)† | 1.779 (1)† | 2.377 (32)† | 6.628 (32)† | 30.04 (32) |
| FCI+ | pcalg | 0.1129 (1) | 1.991 (1)† | 7.43 (1)† | 12.45 (1)† | 32.54 (1)† | 130.1 (1) |
| FCI+ | WhyDRA | **0.02979 (8)** | **0.7856 (8)†** | **3.089 (32)†** | **3.458 (32)†** | **9.766 (32)†** | **49.86 (32)** |
| CFCI | Andrey | 0.135 (4)† | **0.2087 (8)†** | **0.7046 (128)†** | **1.158 (128)†** | × | **10.04 (64)†** |
| CFCI | pcalg | 0.5061 (2)† | TMO | TMO | TMO | TMO | × |
| CFCI | WhyDRA | **0.1055 (16)†** | TMO | TMO | TMO | TMO | TMO |
| GFCI | Andrey | **0.1666 (2)** | **0.4408 (16)** | × | × | **16.88 (32)†** | **130.1 (32)†** |
| GFCI | Tetrad | 1.708 (8) | 11.91 (4) | **170.2 (32)** | **1391 (128)** | 5389 (32) | × |
| GFCI | WhyDRA | 0.3005 (1)† | TMO | TMO | TMO | TMO | TMO |

</details>

<details>
<summary>Fit protocol and dataset provenance</summary>

Each size uses one fixed mixed SCMGen graph (graph seed 0) and 10,000 observations. Fit seeds 0–4 repeat discovery on those same observations. The 10-, 50-, 100- and 500-node inputs come from the frozen reviewer release. The 150- and 250-node inputs were reconstructed twice from the original pinned recipe, with matching observation and ground-truth hashes. [Reviewer release](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/releases/tag/demo-cpu-review-v1) · [Lotus provenance](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/issues/7#issuecomment-7345041883) · [CUDA input release](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks/releases/tag/mixed-paper-inputs-v1)

Full fits use Fisher–Z at α = 0.05, unrestricted conditioning depth, single-threaded BLAS and a fresh process. Whydra v0.2.0 ran on native Windows with CUDA 12.8. Paper fits used logical CPU 2. Before the host rebooted at 14:46 UTC, a background CPU-only R FCI pilot used logical CPU 0 on a separate physical core of the same host. The fit timer covers model construction, data transfer, search and synchronization. Worker startup and Whydra kernel loading occur before the timer. The initial limit is 30 minutes per fit. Eligible configurations receive a three-hour retry. A retry outcome supersedes the earlier one for the same fit seed. [CUDA benchmark](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks) · [Whydra source](https://github.com/sb-ai-lab/Whydra/tree/23e8ca00eb285bac531d515103ef453ba7ef9ce8)

Frozen six-size input manifest SHA-256 `8f9245025e4a1e25494d928ad09ab7671289d6bcb29bd45af689b12135b24c62`.

</details>

The earlier 100-node layered pilot used five different graphs and is withdrawn from this mixed-graph comparison.
