[![INFORMS Journal on Computing Logo](https://INFORMSJoC.github.io/logos/INFORMS_Journal_on_Computing_Header.jpg)](https://pubsonline.informs.org/journal/ijoc)

# Dynamic Advance Scheduling

This archive is distributed in association with the [INFORMS Journal on Computing](https://pubsonline.informs.org/journal/ijoc) under the [MIT License](LICENSE).

The software and data in this repository are a snapshot of the software and data that were used in the research reported in the paper *Dynamic Advance Scheduling* by [authors]. The snapshot is based on [this SHA](https://github.com/[owner]/[repository]/commit/[SHA]) in the development repository.

## Cite

To cite the contents of this repository, please cite both the paper and this repository, using their respective DOIs.

https://doi.org/10.1287/ijoc.[number]

https://doi.org/10.1287/ijoc.[number].cd

Below is the BibTeX for citing this snapshot of the repository.

```bibtex
@misc{DynamicAdvanceScheduling,
  author =        {[authors]},
  publisher =     {INFORMS Journal on Computing},
  title =         {Dynamic Advance Scheduling},
  year =          {[year]},
  doi =           {10.1287/ijoc.[number].cd},
  url =           {https://github.com/INFORMSJoC/[number]},
  note =          {Available for download at https://github.com/INFORMSJoC/[number]},
}
```

## Description

The code models multi-class, multi-appointment advance scheduling, such as radiation-therapy booking, as a discounted Markov decision process with a random geometric horizon. It computes

* **policies:** the myopic policy, the ALP policy, and the ALP-based and PO-based penalized hindsight policies;
* **lower bounds:** the ALP lower bound, the zero-penalty lower bound, the ALP-based and PO-based penalized lower bounds, and the partial-information relaxation lower bound (future arrivals known, termination time unknown);
* **penalty coefficients:** the ALP coefficients by row generation, and the PO coefficients by the cutting-plane method with a policy-based control variate.

| Folder or file | Contents |
|---|---|
| `environment/` | Scheduling MDP: state transition, costs, arrivals, waiting-cost schedules |
| `decision_maker/` | Policies: myopic, ALP (`alp_rg_agent.py`), penalized hindsight and PO training (`approximate_q_agent.py`) |
| `generating_function/` | Penalties built from an affine value function approximation (the paper uses `absorption_alp_penalty`) |
| `metaheuristic_algorithm/` | Row generation for the ALP, cutting-plane master problem for PO |
| `importance_sampling/` | Sample paths and stratified horizon proposals |
| `commands/` | Command files `table_*.dat` for every experiment in the paper |
| `generate_params.py`, `param_generation/` | Build the command files |
| `run.py` | Runs one line of a command file |
| `analysis/` | Builds every table and figure of the paper from the results |
| `experiments/` | Instance configurations (`experiment_config.py`) and result loaders (`new_result_aggregration.py`) |
| `test/` | Unit and regression tests |

## Building

Requirements:

* Python 3.11
* Gurobi 12 with a valid license (`gurobipy`)
* `numpy`, `scipy`, `pandas`, `matplotlib`, `tqdm`

```bash
pip install gurobipy numpy scipy pandas matplotlib tqdm
```

On the Digital Research Alliance of Canada clusters, the experiments were run with

```bash
module load StdEnv/2023 scipy-stack/2026a gurobi/12.0.0
source ~/env_gurobi/bin/activate
```

## Results

Each table and figure of the paper is built from result files by one module in `analysis/`. The module writes a `.tex` or `.svg` file to `experiments/figures/`.

| Paper item | Section | Command files | Result folders in `experiments/results/` | Analysis module |
|---|---|---|---|---|
| Table `tab:treatment_pattern_and_penalty_toy_study_1` | 7.2 | input data | `toy_case_config(6, 4)` in `experiments/experiment_config.py` | none |
| Table `tab:lb_gap_partial_relaxation` | 7.2.1 | `commands/table_toy64_lb_eval_po.dat`, `commands/table_toy64_capacity_lb_eval_po.dat` | `toy64_lb_*_bounds` | `analysis.tables.lb_gap_partial_relaxation` |
| Table `tab:policy_performance_scaling` | 7.2.2 | `commands/table_toy_scaled.dat`, `commands/table_toy_scaled_po_policy.dat` | `toy_scaled`, `toy_scaled_po_policy` | `analysis.tables.policy_performance_scaling` |
| Table `tab:case_study_inputs` | 7.3 | input data | `ejor` configuration in `experiments/experiment_config.py` | none |
| Table `tab:saure_ejor_steady_state` | 7.3 | `commands/table_alp_steady_state.dat`, `commands/table_cs_partial_ir.dat` | `cs_alp_steady_state`, `cs_alp_steady_state_partial_ir` | `analysis.tables.saure_ejor_steady_state` |
| Figure `fig:cs_matched_states` | 7.3 | `commands/table_alp_steady_state.dat` | `cs_alp_steady_state` | `analysis.figures.cs_all_states` |
| Table `tab:case_study_thresholds` | 7.3 | `commands/table_alp_steady_state.dat` | `cs_alp_steady_state` | `analysis.tables.case_study_thresholds` |
| Table `tab:case_study_thresholds_replication` | B.3 | `commands/table_saure_ejor_replication_2048.dat` | `cs_saure_replication_2048` | `analysis.tables.saure_ejor_replication` |
| Table `tab:saure_ejor_replication` | B.3 | `commands/table_saure_ejor_replication_2048.dat` | `cs_saure_replication_2048` | `analysis.tables.saure_ejor_replication` |

The costs reported by Saure et al. (2012) in Table `tab:saure_ejor_replication` are copied from their paper and are not computed here.

## Replicating

Download the data archive first (Step 0). With it, Step 2 rebuilds every table and figure in a few minutes. Step 1 reruns the experiments, which takes several thousand CPU hours. All commands are run from the repository root.

### Step 0. Get the data

The command files and the results are too large for Git, so they are in a separate archive, `mcmadasp_replication_data.tar.gz` (152 MB compressed, 1.2 GB unpacked), available at [download link to be added]. Unpack it in the repository root:

```bash
tar -xzf mcmadasp_replication_data.tar.gz
```

SHA-256 of the archive: `d0d533400eb5e154fbbc3fa41a5dcade6f3e511ad0792346d6d36789744382d2`.

| Path | Contents |
|---|---|
| `commands/` | The 12 command files of the paper |
| `experiments/results/toy64_lb_bounds_summary.jsonl`, `toy64_lb_capacity_summary.jsonl` | Results of `table_toy64_lb_eval_po.dat` and `table_toy64_capacity_lb_eval_po.dat`: the five costs per path used by Table `tab:lb_gap_partial_relaxation` |
| `experiments/results/toy_scaled/records.jsonl`, `toy_scaled_po_policy/records.jsonl` | Results of `table_toy_scaled.dat` and `table_toy_scaled_po_policy.dat`: the policy costs and lower bounds per path used by Table `tab:policy_performance_scaling` |
| `experiments/results/cs_alp_steady_state/analysis_cache/` | Numbers of the case-study tables and of the figure, computed from the 5.8 GB of results of `table_alp_steady_state.dat` |
| `experiments/results/cs_alp_steady_state_partial_ir/` | Results of `table_cs_partial_ir.dat` |
| `experiments/results/cs_saure_replication_2048/analysis_cache/` | Numbers of the two replication tables, computed from the 6.8 GB of results of `table_saure_ejor_replication_2048.dat` |
| `experiments/results/*_alp_alpcoef/`, `toy_scaled/alp_train.jsonl`, `toy_scaled_alp_penalty/`, `toy_scaled_alp/`, `cs_alp_train/` | Fitted ALP and PO coefficients read by `generate_params.py` |

The full case-study results are not included. The case-study modules read the cached numbers; to recompute them, run `table_alp_steady_state.dat` and `table_saure_ejor_replication_2048.dat` and add `--refresh`.

### Step 1. Run the command files

All command files are in `commands/`; [Generating the command files](#generating-the-command-files) shows how they were written. Each line of a command file is one self-contained job,

```text
<line id> python run.py --params '<JSON records>'
```

Every record fixes the instance, the sample path, the random seeds, and the fitted ALP and PO coefficients. To run line `k` of a command file on a local machine:

```bash
sed -n "${k}p" commands/table_toy_scaled.dat | cut -d' ' -f2- | bash
```

Results are appended as JSON lines to `experiments/results/<experiment_name>/<job id>.jsonl`, where `experiment_name` is set in each record.

The paper ran the command files with Meta Farm on Slurm clusters: copy the command file to `table.dat` in the repository root and run `submit.run <workers> -auto` (the farm scripts are `job_script.sh` and `single_case.sh`). Each worker uses one Gurobi environment for the policy and up to 16 for the scenario problems, so the number of workers must respect the Gurobi license limit.

| Command file | Lines | Paths | Each path computes |
|---|---:|---:|---|
| `commands/table_toy64_lb_eval_po.dat` | 2,560 | 40,960 | Zero-penalty, ALP-based penalized, PO-based penalized and partial-information relaxation costs |
| `commands/table_toy64_capacity_lb_eval_po.dat` | 512 | 8,192 | The same costs for \((C_r,C_o)=(7,3)\) and \((8,2)\) |
| `commands/table_toy_scaled.dat` | 896 | 12,288 | Costs of the ALP, myopic and ALP-based penalized hindsight policies, and the zero-penalty, ALP-based penalized and partial-information relaxation costs |
| `commands/table_toy_scaled_po_policy.dat` | 896 | 12,288 | Cost of the PO-based penalized hindsight policy on the same paths |
| `commands/table_alp_steady_state.dat` | 2,048 | 2,048 | Case study: costs of the three policies after a 750-day warm-up under the ALP policy, and the zero-penalty and ALP-based penalized relaxation costs |
| `commands/table_cs_partial_ir.dat` | 2,048 | 2,048 | Case study: partial-information relaxation cost on the same paths |
| `commands/table_saure_ejor_replication_2048.dat` | 998 | 2,048 | Case-study replication: ALP and myopic policies from an empty system |

Every information-relaxation problem keeps the first-period decision integer and relaxes later decisions to be continuous.

### Step 2. Build the tables and the figure

```bash
python -m analysis.tables.lb_gap_partial_relaxation
```

```bash
python -m analysis.tables.policy_performance_scaling
```

```bash
python -m analysis.tables.saure_ejor_steady_state
```

```bash
python -m analysis.figures.cs_all_states
```

```bash
python -m analysis.tables.case_study_thresholds
```

```bash
python -m analysis.tables.saure_ejor_replication
```

Options:

* `--out-dir DIR` writes the output somewhere other than `experiments/figures/`.
* `lb_gap_partial_relaxation --records PATH ...` reads result folders or `.jsonl` files. By default it reads `experiments/results/toy64_lb_bounds_summary.jsonl` and `experiments/results/toy64_lb_capacity_summary.jsonl`, which keep only the five costs per path that the table needs.
* `policy_performance_scaling --records PATH ... --po-records PATH ...` reads result folders or `.jsonl` files. By default it reads `experiments/results/toy_scaled/` and `experiments/results/toy_scaled_po_policy/`; several folders can be given, for example when the paths were run on different clusters.
* `--results-dir DIR` sets the result folder of the case-study modules. Numbers are cached in `<result folder>/analysis_cache/`, and `--refresh` rebuilds them from the records.

### Generating the command files

The files in `commands/` were written by `generate_params.py` (and, for one file, `param_generation/toy_scaled_po_policy.py`). The commands below write them again. Run them from the repository root, in the order given, because the evaluation files embed coefficients fitted by the training files. `generate_params.py` appends to an existing `--dat` file, so delete the old file first.

Each command reads coefficient files from `experiments/results/`:

| Coefficient file | Contents | How it is produced |
|---|---|---|
| `toy64_lb_<setting>_alp_alpcoef/alp_train.jsonl` | ALP coefficients of the illustrative settings | Fitted by row generation inside `generate_params.py` the first time an ALP is needed, then reused |
| `toy64_lb_<setting>_alp_alpcoef/po_train.jsonl` | PO coefficients of the illustrative settings | Results of `table_toy64_po_train.dat` and `table_toy64_capacity_po_train.dat`, copied from `toy64_lb_<setting>_alp/` |
| `toy_scaled/alp_train.jsonl` | ALP coefficients of the three instance sizes | Results of `table_toy_train_alp.dat` |
| `toy_scaled_alp_penalty/alp_penalty_n<size>.jsonl` | The same ALP coefficients, one file per instance size | Copied from `toy_scaled/alp_train.jsonl` |
| `toy_scaled_alp/` | PO coefficients of the three instance sizes | Results of `table_toy_scaled_po_train.dat` |
| `cs_alp_train/alp_penalty.jsonl` | ALP coefficients of the case study | ALP fitted by row generation on the case-study instance |

**1. ALP for the instance-scaling study** (`table_toy_train_alp.dat`)

```bash
python generate_params.py train --method alp toy_scaled --dat commands/table_toy_train_alp.dat
```

**2. PO for the lower-bound table** (`table_toy64_po_train.dat`, one line per setting, sample-path seeds 420000, 420030, …, 420270)

```bash
TA='{"current_decision_var_type": "continuous", "future_decision_var_type": "continuous", "sample_path_length_proposal": {"type": "stratified_geometric", "discount_factor_proposal": 0.99, "num_strata": 256}, "save_path_certificates": true}'
seed=420000
for item in occupancy:0.2 occupancy:0.5 occupancy:0.9 type1_share:0.3 type1_share:0.5 type1_share:0.9 type2_target:3 type2_target:5 type1_cost:10 type1_cost:200; do
  e=${item%%:*}; v=${item#*:}
  python generate_params.py train toy64_lb_$e --variants $v \
    --penalty-function absorption_alp_penalty --reset-init-state \
    --init-coefficients experiments/results/toy64_lb_${e}_alp_alpcoef/alp_train.jsonl \
    --policy-centering --cap-policy alp --alp-value-floor --sample-path-number 512 --workers 32 \
    --max-iterations 1500 --absolute-gap-tolerance 1e-6 --sample-paths-seed $seed \
    --agent-args "$TA" --dat commands/table_toy64_po_train.dat
  seed=$((seed + 30))
done
```

**3. PO for the capacity rows of the lower-bound table** (`table_toy64_capacity_po_train.dat`)

```bash
python generate_params.py train toy64_lb_capacity --variants 7,8 \
  --penalty-function absorption_alp_penalty --reset-init-state \
  --init-coefficients experiments/results/toy64_lb_capacity_alp_alpcoef/alp_train.jsonl \
  --policy-centering --cap-policy alp --alp-value-floor --sample-path-number 512 --workers 32 \
  --max-iterations 1500 --absolute-gap-tolerance 1e-6 --sample-paths-seed 420300 \
  --agent-args "$TA" --dat commands/table_toy64_capacity_po_train.dat   # TA as in step 2
```

**4. PO for the instance-scaling study** (`table_toy_scaled_po_train.dat`)

```bash
python generate_params.py train toy_scaled \
  --penalty-function absorption_alp_penalty \
  --init-coefficients experiments/results/toy_scaled/alp_train.jsonl \
  --policy-centering --cap-policy alp --alp-value-floor --sample-path-number 512 --sample-paths-seed 420400 \
  --workers 32 --max-iterations 1500 --absolute-gap-tolerance 1e-6 \
  --agent-args '{"current_decision_var_type": "continuous", "future_decision_var_type": "continuous", "save_path_certificates": true, "sample_path_length_proposal": {"type": "stratified_geometric", "discount_factor_proposal": 0.99, "num_strata": 256}}' \
  --dat commands/table_toy_scaled_po_train.dat
```

**5. Lower bounds of Table `tab:lb_gap_partial_relaxation`** (`table_toy64_lb_eval_po.dat`, `table_toy64_capacity_lb_eval_po.dat`)

```bash
P='{"type": "stratified_geometric", "discount_factor_proposal": 0.99, "num_strata": 2048}'
for item in occupancy::768 type1_share::768 type2_target:3,5:512 type1_cost:10,200:512; do
  e=${item%%:*}; rest=${item#*:}; v=${rest%%:*}; g=${rest##*:}
  V=(); [ -n "$v" ] && V=(--variants "$v")
  F=experiments/results/toy64_lb_${e}_alp_alpcoef
  python generate_params.py lowerbound toy64_lb_$e "${V[@]}" --paths 4096 --eval-proposal "$P" \
    --penalty-function absorption_alp_penalty --penalty-coefficients $F --alp-coefficients $F/alp_train.jsonl \
    --seed-offset 7100 --partial-ir --groups $g --name toy64_lb_${e}_bounds --dat commands/table_toy64_lb_eval_po.dat
done
F=experiments/results/toy64_lb_capacity_alp_alpcoef
python generate_params.py lowerbound toy64_lb_capacity --variants 7,8 --paths 4096 --eval-proposal "$P" \
  --penalty-function absorption_alp_penalty --penalty-coefficients $F --alp-coefficients $F/alp_train.jsonl \
  --seed-offset 7100 --partial-ir --groups 7:256,8:256 --name toy64_lb_capacity_bounds \
  --dat commands/table_toy64_capacity_lb_eval_po.dat
```

**6. Policies and bounds of Table `tab:policy_performance_scaling`** (`table_toy_scaled.dat`, `table_toy_scaled_po_policy.dat`)

```bash
F=experiments/results/toy_scaled_alp_penalty
python generate_params.py eval toy_scaled --policies row_gen_alp,myopic,alp_penalized_hindsight \
  --alp-coefficients $F --alp-policy-coefficients $F --penalty-dir $F \
  --policy-spec '{"alp_penalized_hindsight": {"sample_path_number": 512, "sample_path_length_proposal": {"type": "stratified_geometric", "discount_factor_proposal": 0.99, "num_strata": 256}}}' \
  --warm-up 100 --warm-up-policy row_gen_alp --init-occupancy 0.5 --paths 4096 --groups 1:256,5:256,10:384 \
  --eval-proposal '{"type": "stratified_geometric", "discount_factor_proposal": 0.99, "num_strata": 1024}' \
  --penalty-function absorption_alp_penalty --seed-offset 7300 --partial-ir --name toy_scaled \
  --dat commands/table_toy_scaled.dat
python -m param_generation.toy_scaled_po_policy --po-dir experiments/results/toy_scaled_alp \
  --dat commands/table_toy_scaled_po_policy.dat --uid-map toy_scaled_po_policy_uid_map.json
```

The second command copies every record of `table_toy_scaled.dat` and replaces the ALP-based penalized hindsight policy with the PO-based one, so both policies are evaluated on the same sample paths.

**7. Case study** (`table_alp_steady_state.dat`, `table_cs_partial_ir.dat`)

```bash
python generate_params.py eval case_study_099_occupancy_l01_scenario_256 --variants 0.5 --init-occupancy 0 \
  --policies approx_penalized_hindsight,row_gen_alp,myopic --warm-up 750 --warm-up-policy row_gen_alp \
  --paths 2048 --groups 2048 \
  --eval-proposal '{"type": "stratified_geometric", "discount_factor_proposal": 0.99, "num_strata": 1024}' \
  --penalty-function absorption_alp_penalty --penalty-dir experiments/results/cs_alp_train \
  --alp-policy-coefficients experiments/results/cs_alp_train/alp_penalty.jsonl --seed-offset 2002 \
  --dat commands/table_alp_steady_state.dat
sed -i '' 's/"experiment_name": "case_study_099_occupancy_l01_scenario_256_alp"/"experiment_name": "cs_alp_steady_state"/g' \
  commands/table_alp_steady_state.dat
python generate_params.py partial-ir --source-dat commands/table_alp_steady_state.dat \
  --source-results experiments/results/cs_alp_steady_state --name cs_alp_steady_state_partial_ir \
  --groups 2048 --dat commands/table_cs_partial_ir.dat
```

The partial-information relaxation file is built from the results of `table_alp_steady_state.dat`: each record starts from the state at the end of the warm-up and extends the arrivals of the same sample path to 917 periods. (On Linux, use `sed -i` without `''`.)

**8. Case-study replication** (`table_saure_ejor_replication_2048.dat`)

```bash
python generate_params.py eval case_study_ejor_replication --policies row_gen_alp,myopic --paths 2048 --warm-up 750 \
  --eval-proposal '{"type": "fixed", "max_length": 749}' --skip-ir \
  --alp-policy-coefficients experiments/results/cs_alp_train/alp_penalty.jsonl \
  --penalty-coefficients experiments/results/cs_alp_train/alp_penalty.jsonl \
  --penalty-function absorption_alp_penalty --name cs_saure_replication_2048 --groups 998 \
  --dat commands/table_saure_ejor_replication_2048.dat
```

These commands write files identical to those in `commands/`, except for three files written by an earlier version of the generator. In `table_toy64_po_train.dat`, `table_alp_steady_state.dat` and `table_cs_partial_ir.dat`, the instances, sample paths, seeds and coefficients are the same, but the record ids (`uid`) and some labels differ, so the jobs compute the same quantities.

### Tests

```bash
python -m pytest test -q
```

Some tests need a Gurobi license and take several minutes.

## Ongoing Development

This code is being developed on an ongoing basis at the author's [GitHub site](https://github.com/[owner]/[repository]).

## Support

For support in using this software, submit an [issue](https://github.com/[owner]/[repository]/issues/new).
