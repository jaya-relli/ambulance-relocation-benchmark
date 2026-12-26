# Experiments of the revised paper
"An Exact QUBO Formulation and Classical Benchmark for Dynamic Ambulance Relocation"

Run every script from the repository root, for example
`OMP_NUM_THREADS=1 python experiments/e1_bound.py 1000`. The result files behind every table and
figure are included, so the tables and figures can be rebuilt without repeating the runs.

The packages are listed in `requirements.txt`.

**Data.** Run once from the repository root:

```bash
for y in 2019 2020 2021 2022 2023; do
  PYTHONPATH=src python src/pull_sffd_data.py --start $y-01-01 --end $((y+1))-01-01 --out data/raw/sf_$y.parquet
done
PYTHONPATH=src python src/phase5_pull_nyc_data.py
gcc -O3 -march=native -ffast-math -shared -o experiments/mv2.dll experiments/mv.c
gcc -O3 -march=native -ffast-math -shared -o experiments/sim2.dll experiments/sim2.c
OMP_NUM_THREADS=1 python experiments/setup_data.py
```

(On Linux or macOS add `-fPIC`; the `.dll` names can stay.)

| Script and arguments | Output | Used in |
|---|---|---|
| inst.py | (module) random instances and penalties | Sections 7.1-7.3 |
| e1_bound.py `1000` | e1_bound.json | Penalty bounds |
| e2_hw.py `noise` / `chain` | e2_noise.json, e2_chain.json | Noise and chains |
| e2c_success.py | e2c_success.json | Success probability |
| e3_solvers.py `2 10 4,6,8,10,15 main 4` | e3_main.json | Solver comparison |
| e3_solvers.py `30 10 8,10,15 long 4` | e3_long.json | Longer runs |
| e3d_equal.py | e3d_equal.json | Comparison with equal sample counts |
| setup_data.py | sf.pkl, si.pkl (not included; rebuilt from raw data) | All simulations |
| fig_inputs.py | fig_inputs.json | Inputs of the fleet figure, extracted from the two files above |
| pol.py, des.py, lib.py | (modules) policies, simulator, exact models | All simulations |
| e6.py `tune <city> 4` | e6_tune_<city>.json | Parameter selection on 2022 |
| e6b.py `main|dep|fleet|lhs|epoch <city> 4` | e6_<mode>_<city>.json | Outcomes, control, fleet, uncertainty, interval |
| e6r.py `4` | e6_retune_sf.json, e6_retest_sf.json | Policies retuned per deployment |
| e5b.py `4` | e5b.json | Operational scale |
| e8_swap.py (uses e4.py) | e8.json | Permanent moves chosen by simulation |
| home3.py | home3.json | Saturation condition |
| mv.c, rt.py | (modules) response-time model and policy; build the C file as `mv2.dll` with `gcc -O3 -march=native -ffast-math -shared -o mv2.dll mv.c` | Response-time policy |
| mq.py | (module) move encoding | Move encoding |
| e9_moves.py `4,6,8,10,15 3 main` | e9_main.json | Solvers on the move encoding |
| e11_enc.py `exact` / `noise` / `embed` / `city` | e11_*.json | Exactness, noise, embedding and city-scale tests of the move encoding |
| e10.py `tune|tunefix|abl22|main|fleet|lhs|epoch <city> 5` | e6_rt_*.json, e10_lhs_<city>.csv | Response-time policy: selection, variants, outcomes, fleet, uncertainty, interval |
| fix_opt.py `<city> 5` | fix_opt_<city>.json | Full search for the best fixed deployment |
| e12_dep.py `5` | e12_deps.json, e6_rt_dep_sf.json, e6_rt_retune_dep.json | Seven fixed deployments with and without relocation |
| e13_fair.py `tune|test <city> 4` | e6_fair_*.json | Return rule selected for the coverage policies |
| e14_si.py `5` | e6_rt_dep_si.json | Fixed deployments in Staten Island |
| ro1.py, ro2.py, ro3.py, ro4.py | printed; places.npz | Measured system: duty periods, travel-time matrix, job sequences, speeds |
| inv.py | inv.npz | Measured system: waiting places and dispatch choice |
| recover.py `syn|yr 0`, recover_real.py | recover_*.txt | Can waiting places be recovered? |
| sim2.c, sys2.py | (modules) simulator driven by the records; build as `sim2.dll` with `gcc -O3 -march=native -ffast-math -shared -o sim2.dll sim2.c` | Measured system |
| val2.py, decomp.py, noise54.py | val2.txt, decomp.json, noise54.txt | Comparison with observed response times; places or even spreading |
| pol2.py `opt 5`, then `tune 5` | pol2_list.json, pol2_tune.json | Fixed posts and policy parameters selected on 2022 |
| pol2_test.py `main|rob 6`, pol2_rob2.py `check|run 6` | pol2_test_*.json, pol2_rob2.json | Test on 2023, robustness, logic check |
| pol2_years.py `6` | pol2_years.json | The selected policies on 2019 to 2023 |
| t_bound.py `<seed> 100` | t_bound_*.txt | Error bound and quality of one QUBO for more than two moves |
| t_*.py | printed checks | Correctness checks |
| gen_tab2.py, then gen_tab3.py, gen_tab_meas.py, make_figs.py | tables, figures | |

`run6.sh`, `run6r.sh`, `run14.sh` and `run15.sh` (measured system) give the order of the simulation runs. City codes are `sf` and
`si`. Timed experiments depend on the machine.
