# Exact Quantum Data Encoding

Reproducibility code and saved results for exact reversible prefix, adjacent-pair, address-affine, and combined prefix/pair encodings of structured integer data.

The frozen workloads contain 300 matched groups and 4,368 representation profiles. The saved results contain point-lookup and sliding-window nearest-neighbor costs for every profile. Resource totals include encoding followed by one query, with the memory kept encoded. Peak qubits include live inputs, outputs, data, and temporary qubits. Final restoration to RAW is excluded.

## Run

Tested with CPython 3.12.16. Run commands from the repository directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The default command verifies file checksums, recomputes the reported averages from saved per-profile counts, and writes five CSV tables and native TikZ figures under `reproduced/figures/`. It does not rerun quantum circuits. The summary is written to `reproduced/summary.json`.

```sh
python -m unittest discover -s tests -v
python reproduce.py --rebuild --validate --phases
```

The second command reconstructs all 8,736 query circuits, verifies their compiled gate-stream hashes and resource counts against the saved results, and executes encoding, inverse encoding, query, and encoding-plus-query checks against an independent integer reference. All physical wires are compared, including preserved inputs and clean workspace. The phase checks execute actual compiled gates on bounded dense states. Allow several minutes for the complete run.

For a smaller run covering the plotted synthetic and ECG groups:

```sh
python reproduce.py --rebuild --validate --phases --group 0278 --group 0296 --group 0297 --group 0298 --group 0299
```

The reported averages use all 150 groups that authorize a combined configuration. Each group contributes its lowest-gate combined configuration, with ties resolved by peak qubits, stored data, and name. The arithmetic mean of per-group reductions is 12.98% for gates and 10.24% for peak qubits against ordinary RAW. Groups have equal weight, including ties and regressions. These are finite logical-circuit results.

## Files

`nativeqknn/` contains the circuit implementations, exact compiler, independent references, validation helpers, and plot exporter. `tests/` contains the focused regression suite. `data/workloads.json.gz` holds the frozen records, queries, public promises, and representation definitions. `results/reference.json.gz` holds audited resource counts, compiled-stream hashes, and original correctness counts. `results/figures.json` holds the five report figure specifications. `checksums.json` covers the published files.

Comments and docstrings have been removed from the Python files. No manuscript, review logs, local paths, or generated circuit archives are included.

## Data and method attribution

The four partly overlapping ECG blocks contain original signed 16-bit lead-I samples from record `records500/00000/00001_hr` in [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/). Their prefix structure was verified in classical input before quantum loading. The original sample values and order are preserved. Only the selected blocks are included, rather than the full recording. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., and Schaeffter, T. (2022). *PTB-XL, a large publicly available electrocardiography dataset*, version 1.0.3. [Dataset DOI](https://doi.org/10.13026/kfzx-aw45). Wagner et al. (2020). *PTB-XL, a large publicly available electrocardiography dataset*. Scientific Data 7, 154. [Publication DOI](https://doi.org/10.1038/s41597-020-0495-6).

The reversible cleanup follows [Bennett (1973)](https://doi.org/10.1147/rd.176.0525). The arithmetic uses [Cuccaro et al. (2004)](https://arxiv.org/abs/quant-ph/0410184). The comparison schedules adapt [Batcher (1968)](https://doi.org/10.1145/1468075.1468121). Relative-phase substitutions are restricted to certified compute/output/uncompute contexts, following the circuit principle studied by [Maslov (2016)](https://doi.org/10.1103/PhysRevA.93.022311).
