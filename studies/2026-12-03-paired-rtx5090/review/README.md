# Verify the paired benchmark

The release groups a primary Eighonet capture, a standalone skeleton replay and the reviewed results. The reviewed archive preserves the original 500-node skeleton trial with its exclusion reason. Only the replacement for cold 500-node seed 1 enters the published table. The other five sizes measured during that replay provide corroborating evidence. [Eighonet release and archive hashes](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks/releases/tag/paired-mixed-rtx5090-20261203)

Run the commands below from the repository root with the staged `mixed-paper-inputs` directory and the study’s metrics interpreter, which supplies NumPy and `whydra-benchmark-metrics` v0.3.0. The independent checker reads the recorded fit intervals, per-process isolation decisions, timestamped GPU traces and graph matrices. It recalculates table cells from the effective repeats and checks adjacency and endpoint scores against the frozen reference data.

```sh
python studies/2026-12-03-paired-rtx5090/review/check_issue.py reviewed-initial-series.zip initial-series.md --interim
```

Use the Markdown report for the same checkpoint. The final table uses the same command without `--interim`. The table renderer can also regenerate a report from the extracted archive's study directory.

```sh
python paired_tables.py --study extracted/matched-timing-clean-20261203 --output initial-series.md --interim
```

To reconstruct a reviewed archive, supply a raw Eighonet capture and the independently measured skeleton replay. Use the SHA-256 values listed in the release for those specific assets.

```sh
python studies/2026-12-03-paired-rtx5090/review/derive_reviewed_view.py primary.zip \
  --base-sha256 PRIMARY_SHA256 \
  --replacement cold-skeleton-supplement.zip --replacement-sha256 b695be036b879e8231668171131ec22d92a226883a33b0a9ab999f1c44795559 \
  --output rebuilt.zip
```
