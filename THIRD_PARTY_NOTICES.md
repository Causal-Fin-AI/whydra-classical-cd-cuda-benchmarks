# CUDA benchmark release notices

- [cuPC-S](baseline_impl/cupc/README.md) and its Windows R adaptation are licensed under [GPLv3](baseline_impl/cupc/LICENSE). In the December 7, 2026 checkpoint, the benchmark authors adapted the R interface in `code/baseline_impl/cupc_full.R` to load the Windows DLL and translate threshold and separation-set indices. The upstream CUDA kernel and `cuPC.R` are unchanged.
- [pcalg 2.7-12](https://cran.r-project.org/package=pcalg) by Markus Kalisch, Alain Hauser and Martin Maechler is licensed under GPL version 2 or later. The [GPLv3 text](baseline_impl/cupc/LICENSE) also covers the copy of `udag2pdagRelaxed` printed in the checkpoint’s `new/pcalg-session.log`.
- [Whydra](https://github.com/sb-ai-lab/Whydra) (copyright 2026, Vadim Porvatov) retains its [Apache 2.0 license](LICENSE) and bundled third-party notices.

The [CPU runner](https://github.com/Causal-Fin-AI/whydra-classical-cd-benchmarks/tree/8932128f9155a799584cbf5709a716b81766e0ed) and [metrics evaluator](https://github.com/Causal-Fin-AI/whydra-benchmark-metrics/tree/33b0cedae10ad0df168f867ac66d68d7a4f25108) are governed by their respective projects’ terms.
