# An Exact QUBO Formulation and Classical Benchmark for Dynamic Ambulance Relocation

Code, derived data and results for the paper of the same title by Jaya Krishna Relli and
Venkata Ramana Kondapalli, Andhra University.

The paper gives two provably exact QUBO encodings of ambulance relocation, compares generic QUBO
solvers with searches on feasible assignments, and tests relocation policies on real dispatch records.
All computation is classical; no quantum hardware was used.

## Main findings

- **Encoding.** With slack variables, no generic QUBO solver reached the optimum for six or more units
  in 2 s without repair. When the variables are moves instead, tabu search solved 109 of 111 city-scale
  decisions. The move encoding is exact for any objective if at most two units move.
- **Outcome.** A response-time policy shortened the simulated mean response time in San Francisco by
  9.2% on held-out data, and gave no gain at the base fleet in Staten Island.
- **Cause.** Almost all of that gain is better placement. Relocation gave no reliable benefit over
  well-chosen fixed posts in five years of San Francisco records.

## Contents

| Folder | Content |
|---|---|
| `experiments/` | Models, solvers, simulators, run scripts and result files. Its [README](experiments/README.md) lists every command |
| `src/` | Data download and preparation, and basic model code used by the experiments |
| `data/processed/` | Derived data: zones, road networks, travel times, fitted demand and service times |

## Quick start

Python 3.12 or later, from the repository root:

```bash
pip install -r requirements.txt
python experiments/make_figs.py        # all figures, written to figures/
python experiments/gen_tab2.py         # result tables, written to experiments/tables/
python experiments/gen_tab3.py
python experiments/gen_tab_meas.py
```

These use the stored results. To repeat the experiments, follow [`experiments/README.md`](experiments/README.md).
Timed solver comparisons depend on the machine and should run on an idle one.

## Data

All primary data are public: San Francisco dispatched calls (DataSF `nuek-vuh3`), New York City EMS
dispatch data (`76xm-jjuj`), the FDNY firehouse listing (`hc8x-tcnd`) and OpenStreetMap. Raw files are not
included; the scripts in `src/` download them. The records are de-identified by their publishers.

## Relation to the earlier repository

This repository replaces the material on the first version of the study in
[ambulance-relocation-qubo](https://github.com/jaya-2023/ambulance-relocation-qubo). That version contained
errors: uncalibrated relocation speeds, parameters set on the test year, busy units counted as available,
and a travel cost for staying in place. Its conclusions should not be used.

## Licence and citation

Code: MIT (`LICENSE`). Data: terms of the original publishers, including share-alike for files derived from
OpenStreetMap (`DATA_LICENSES.md`). Citation details are in `CITATION.cff`.
Version 2.0.0 is archived at https://doi.org/10.5281/zenodo.25645571.
