## Matched CUDA fit times on the paper’s mixed graphs

[Original Lotus CPU tables](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/issues/7#issuecomment-7257306550) · [Benchmark source](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks) · [Frozen six-size inputs](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks/releases/tag/mixed-paper-inputs-v1) · [Paired records and metrics](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks/releases/tag/paired-mixed-rtx5090-20261203)

**Interim checkpoint.** The 30-minute series is complete for both timing modes at all six sizes. All 293 full-graph attempts and all 60 PC skeleton comparisons have been independently verified. Each numeric fit time is a five-repeat median. All 60 cuPC-S/Whydra skeleton pairs returned identical edges.

At 50 nodes Whydra PC took **0.6515 s cold and 0.01241 s warm**. All five outputs in each mode passed the structural audit. For the 500-node PC skeleton, Whydra took **0.7072 s cold and 0.06840 s warm**, and cuPC-S took **0.08975 s cold and 0.08639 s warm**.

**Only the warm 250-node RAI retry is running.** Both modes reached the initial **1,800 s** worker deadline. The cold retry also reached its **10,800 s** deadline. The warm retry began at **18:24:10 UTC on 3 December**, with its deadline at **21:24:10 UTC (00:24:10 on 4 December in Istanbul)**. Cold has finished. In the archived retry plan, cold has 0 outstanding slots and warm has 5 outstanding slots. The four later seeds are skipped if seed 0 times out.

The independent reviewer checked every table cell against the raw data. All 125 full-graph pairs with native outputs in both modes had identical matrices. The preliminary 48-fit batch taken under competing GPU load is excluded. One cold 500-node skeleton trial with a 19.267-second gap in device monitoring was replaced by a fresh trial of the same seed. [Executed benchmark code](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks/tree/c7cd35e6518d8f3b2780c46fc6d124e198ae6e8f)

Median seconds on one Eighonet RTX 5090 and one host CPU worker. Each column gives the number of nodes. A **cold** measurement is the first fit in a fresh process after CUDA and native dependencies are ready. A **warm** measurement follows exactly one discarded fit of the same algorithm and implementation on the frozen 10-node input (seed 0). Target fits use seeds 0–4 on the same 10,000 observations for each size. Andrey uses GPU correlation and CPU Fisher–Z search.

| Algorithm / stage | Library | Mode | 10 | 50 | 100 | 150 | 250 | 500 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PC | Andrey (hybrid) | cold | 0.7799 | 0.7413 | 0.7916<sup>++</sup> | 0.8565<sup>++</sup> | 1.034<sup>++</sup> | 2.042<sup>++</sup> |
| PC | Andrey (hybrid) | warm | 0.006061 | 0.02137 | 0.06897<sup>++</sup> | 0.1296<sup>++</sup> | 0.3045<sup>++</sup> | 1.306<sup>++</sup> |
| PC | Whydra CUDA | cold | 1.162 | 0.6515 | 0.6661† | 0.7078† | 0.737† | 0.9221† |
| PC | Whydra CUDA | warm | 0.00672 | 0.01241 | 0.03928† | 0.03196† | 0.05758† | 0.2385† |
| FCI | Andrey (hybrid) | cold | 0.8014 | 0.7585 | 0.948<sup>++</sup> | 1.026<sup>++</sup> | 3.163† | 3.141† |
| FCI | Andrey (hybrid) | warm | 0.009169 | 0.03335 | 0.2378<sup>++</sup> | 0.303<sup>++</sup> | 2.431† | 2.389† |
| FCI | Whydra CUDA | cold | 1.079 | 0.6973 | 0.8903<sup>++</sup> | 0.9156<sup>++</sup> | 2.862† | 1.626† |
| FCI | Whydra CUDA | warm | 0.01397 | 0.0265 | 0.2264<sup>++</sup> | 0.1918<sup>++</sup> | 2.121† | 0.9802† |
| RAI | Whydra CUDA | cold | 1.213 | 1.142<sup>++</sup> | 1.239<sup>++</sup> | 1.4<sup>++</sup> | 10,800 (TMO) | 3.318<sup>++</sup> |
| RAI | Whydra CUDA | warm | 0.006346 | 0.02882<sup>++</sup> | 0.09239<sup>++</sup> | 0.1977<sup>++</sup> | 1,800 (TMO)‡ | 2.097<sup>++</sup> |
| PC skeleton | cuPC-S | cold | 0.005411 | 0.007982 | 0.03239 | 0.03409 | 0.06158 | 0.08975 |
| PC skeleton | cuPC-S | warm | 0.001237 | 0.003866 | 0.02836 | 0.03071 | 0.05795 | 0.08639 |
| PC skeleton | Whydra CUDA | cold | 0.6467 | 0.6616 | 0.6435 | 0.6509 | 0.6805 | 0.7072 |
| PC skeleton | Whydra CUDA | warm | 0.00523 | 0.009946 | 0.01714 | 0.02251 | 0.03585 | 0.0684 |

**<sup>++</sup>** means every observed fit in the cell produced a rejected graph or raised an explicit invalid-graph error. The number is the median measured fit interval through return or exception. **†** marks a runner-accepted graph rejected by the independent audit. **?** means an audit is unresolved. **‡** marks an incomplete cell. A count such as (3/5) gives the repeats contributing to the median. **TMO** gives a measured timeout limit or an explicit policy inference. **×** means attempts yielded no usable timing for these categories. **—** means no measurement.

Full fits measure the defensive input copy, model construction, search and synchronized native host endpoint matrix. PC skeleton rows stop at the synchronized host adjacency, before orientation. Both clocks exclude imports, file I/O, discarded warmup, benchmark-side graph validation and scoring. cuPC-S supports conditioning through order 14. The 1,800-second initial and 10,800-second retry limits are whole-worker deadlines, including preparation and any warmup. Eligible full fits can retry. The retry outcome supersedes the initial outcome for the same fit seed.

<details>
<summary>Structural validity, memory and graph quality</summary>

### Independent structural validity

Counts include measured, non-timeout full-graph attempts from both phases.

| Algorithm | Library | Mode | Audit passes / measured non-timeout attempts | Awaiting audit |
| --- | --- | --- | --- | --- |
| PC | Andrey (hybrid) | cold | 10/30 | 0 |
| PC | Whydra CUDA | cold | 10/30 | 0 |
| FCI | Andrey (hybrid) | cold | 10/30 | 0 |
| FCI | Whydra CUDA | cold | 10/30 | 0 |
| RAI | Whydra CUDA | cold | 5/25 | 0 |
| PC | Andrey (hybrid) | warm | 10/30 | 0 |
| PC | Whydra CUDA | warm | 10/30 | 0 |
| FCI | Andrey (hybrid) | warm | 10/30 | 0 |
| FCI | Whydra CUDA | warm | 10/30 | 0 |
| RAI | Whydra CUDA | warm | 5/25 | 0 |

### Peak memory at 100 and 500 nodes

Medians in MiB across runner-accepted repeats. Parentheses give measurement counts. Full fits report sampled process-tree peak RSS over the worker lifetime, including startup and warmup. Skeletons report the OS process-lifetime peak working set through measured return. NVML reports process-attributable GPU samples when Windows exposes them. PyTorch shows allocator peaks reset after any warmup and includes live allocations at the start of the measured fit. Native cuPC buffers bypass PyTorch. Windows PSS is unavailable.

| Algorithm / stage | Library | Mode | Nodes | Process RSS | NVML GPU | PyTorch allocated |
| --- | --- | --- | --- | --- | --- | --- |
| PC | Whydra CUDA | cold | 100 | 5086 (5) | — | 16 (5) |
| PC | Whydra CUDA | cold | 500 | 5096 (5) | — | 115.1 (5) |
| FCI | Andrey (hybrid) | cold | 500 | 5283 (5) | — | 88.24 (5) |
| FCI | Whydra CUDA | cold | 500 | 5279 (5) | — | 115.1 (5) |
| PC skeleton | cuPC-S | cold | 100 | 3824 (5) | — | — |
| PC skeleton | cuPC-S | cold | 500 | 3909 (5) | — | — |
| PC skeleton | Whydra CUDA | cold | 100 | 5092 (5) | — | 16 (5) |
| PC skeleton | Whydra CUDA | cold | 500 | 5196 (5) | — | 115.1 (5) |
| PC | Whydra CUDA | warm | 100 | 5121 (5) | — | 23.4 (5) |
| PC | Whydra CUDA | warm | 500 | 5125 (5) | — | 123.2 (5) |
| FCI | Andrey (hybrid) | warm | 500 | 5284 (5) | — | 88.24 (5) |
| FCI | Whydra CUDA | warm | 500 | 5280 (5) | — | 123.2 (5) |
| PC skeleton | cuPC-S | warm | 100 | 3831 (5) | — | — |
| PC skeleton | cuPC-S | warm | 500 | 3926 (5) | — | — |
| PC skeleton | Whydra CUDA | warm | 100 | 5118 (5) | — | 23.4 (5) |
| PC skeleton | Whydra CUDA | warm | 500 | 5303 (5) | — | 123.2 (5) |

### Graph quality

Full-graph metrics require independently valid predictions and validated references. Skeleton scores use undirected adjacency. Parentheses give available counts.

| Algorithm | Library | Mode | Nodes | Skeleton F1 | Endpoint SHD | SIDWhydra |
| --- | --- | --- | --- | --- | --- | --- |
| PC | Andrey (hybrid) | cold | 10 | 0.8333 (5) | 30 (5) | 66 (5) |
| PC | Andrey (hybrid) | cold | 50 | 0.8256 (5) | 92 (5) | 746 (5) |
| PC | Whydra CUDA | cold | 10 | 0.8333 (5) | 30 (5) | 66 (5) |
| PC | Whydra CUDA | cold | 50 | 0.8256 (5) | 90 (5) | 684 (5) |
| FCI | Andrey (hybrid) | cold | 10 | 0.8235 (5) | 28 (5) | 44 (5) |
| FCI | Andrey (hybrid) | cold | 50 | 0.8047 (5) | 110 (5) | 652 (5) |
| FCI | Whydra CUDA | cold | 10 | 0.8235 (5) | 28 (5) | 44 (5) |
| FCI | Whydra CUDA | cold | 50 | 0.8047 (5) | 110 (5) | 652 (5) |
| RAI | Whydra CUDA | cold | 10 | 0.7692 (5) | 37 (5) | 64 (5) |
| PC | Andrey (hybrid) | warm | 10 | 0.8333 (5) | 30 (5) | 66 (5) |
| PC | Andrey (hybrid) | warm | 50 | 0.8256 (5) | 92 (5) | 746 (5) |
| PC | Whydra CUDA | warm | 10 | 0.8333 (5) | 30 (5) | 66 (5) |
| PC | Whydra CUDA | warm | 50 | 0.8256 (5) | 90 (5) | 684 (5) |
| FCI | Andrey (hybrid) | warm | 10 | 0.8235 (5) | 28 (5) | 44 (5) |
| FCI | Andrey (hybrid) | warm | 50 | 0.8047 (5) | 110 (5) | 652 (5) |
| FCI | Whydra CUDA | warm | 10 | 0.8235 (5) | 28 (5) | 44 (5) |
| FCI | Whydra CUDA | warm | 50 | 0.8047 (5) | 110 (5) | 652 (5) |
| RAI | Whydra CUDA | warm | 10 | 0.7692 (5) | 37 (5) | 64 (5) |

| Library | Mode | Nodes | Skeleton F1 | Adjacency SHD | Pairs with identical edges |
| --- | --- | --- | --- | --- | --- |
| cuPC-S | cold | 10 | 0.8333 (5) | 6 (5) | 5/5 |
| cuPC-S | cold | 50 | 0.8256 (5) | 30 (5) | 5/5 |
| cuPC-S | cold | 100 | 0.8056 (5) | 70 (5) | 5/5 |
| cuPC-S | cold | 150 | 0.838 (5) | 92 (5) | 5/5 |
| cuPC-S | cold | 250 | 0.8238 (5) | 175 (5) | 5/5 |
| cuPC-S | cold | 500 | 0.8343 (5) | 342 (5) | 5/5 |
| Whydra CUDA | cold | 10 | 0.8333 (5) | 6 (5) | 5/5 |
| Whydra CUDA | cold | 50 | 0.8256 (5) | 30 (5) | 5/5 |
| Whydra CUDA | cold | 100 | 0.8056 (5) | 70 (5) | 5/5 |
| Whydra CUDA | cold | 150 | 0.838 (5) | 92 (5) | 5/5 |
| Whydra CUDA | cold | 250 | 0.8238 (5) | 175 (5) | 5/5 |
| Whydra CUDA | cold | 500 | 0.8343 (5) | 342 (5) | 5/5 |
| cuPC-S | warm | 10 | 0.8333 (5) | 6 (5) | 5/5 |
| cuPC-S | warm | 50 | 0.8256 (5) | 30 (5) | 5/5 |
| cuPC-S | warm | 100 | 0.8056 (5) | 70 (5) | 5/5 |
| cuPC-S | warm | 150 | 0.838 (5) | 92 (5) | 5/5 |
| cuPC-S | warm | 250 | 0.8238 (5) | 175 (5) | 5/5 |
| cuPC-S | warm | 500 | 0.8343 (5) | 342 (5) | 5/5 |
| Whydra CUDA | warm | 10 | 0.8333 (5) | 6 (5) | 5/5 |
| Whydra CUDA | warm | 50 | 0.8256 (5) | 30 (5) | 5/5 |
| Whydra CUDA | warm | 100 | 0.8056 (5) | 70 (5) | 5/5 |
| Whydra CUDA | warm | 150 | 0.838 (5) | 92 (5) | 5/5 |
| Whydra CUDA | warm | 250 | 0.8238 (5) | 175 (5) | 5/5 |
| Whydra CUDA | warm | 500 | 0.8343 (5) | 342 (5) | 5/5 |

</details>
