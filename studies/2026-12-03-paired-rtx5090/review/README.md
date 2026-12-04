# Verify the paired benchmark

The release groups a primary Eighonet capture, a standalone skeleton replay and the reviewed results. The reviewed archive preserves the original 500-node skeleton trial with its exclusion reason. Only the replacement for cold 500-node seed 1 enters the published table. The other five sizes measured during that replay provide corroborating evidence. [Eighonet release and archive hashes](https://github.com/Causal-Fin-AI/whydra-classical-ci-cuda-benchmarks/releases/tag/paired-mixed-rtx5090-20261203)

Run the commands below from the repository root with the staged `mixed-paper-inputs` directory and the study’s metrics interpreter, which supplies NumPy and `whydra-benchmark-metrics` v0.3.0. The independent checker reads the recorded fit intervals, per-process isolation decisions, timestamped GPU traces and graph matrices. It recalculates table cells from the effective repeats and checks adjacency and endpoint scores against the frozen reference data.

```sh
python studies/2026-12-03-paired-rtx5090/review/check_issue.py paired-final-reviewed.zip studies/2026-12-03-paired-rtx5090/results.md
```

The table renderer can also regenerate the final report's data tables from the extracted reviewed archive. To verify an earlier checkpoint, use the Markdown and archive from that checkpoint and pass `--interim`.

```sh
python paired_tables.py --study extracted/matched-timing-clean-20261203 --output final-tables.md
```

To reconstruct a reviewed archive, supply a raw Eighonet capture and the independently measured skeleton replay. Use the SHA-256 values listed in the release for those specific assets.

```sh
python studies/2026-12-03-paired-rtx5090/review/derive_reviewed_view.py paired-final-raw.zip \
  --base-sha256 6fd885b61ebf0325076ef6e0fc5dea880a9d96514b1fb69d8fd1686d16c568a2 \
  --replacement cold-skeleton-supplement.zip --replacement-sha256 b695be036b879e8231668171131ec22d92a226883a33b0a9ab999f1c44795559 \
  --output rebuilt.zip
```
