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
| `data/coefficients/` | ALP and PO coefficients fitted for the paper |
| `generate_params.py`, `param_generation/` | Write the command files `commands/table_*.dat` |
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

Replication has three steps: write the command files, run them, and build the tables and the figure from the results. All commands are run from the repository root.

The results are not part of this repository: they take several thousand CPU hours to compute and about 13 GB of disk. They are available from the authors on request.

### Step 1. Write the command files

Every command file is written by `generate_params.py`, and the evaluation files embed fitted ALP and PO coefficients. The coefficients used in the paper are in `data/coefficients/`. Copy them to where `generate_params.py` reads them,

```bash
mkdir -p experiments/results && cp -R data/coefficients/. experiments/results/
```

and then run commands 1 to 4 below. To fit the coefficients yourself instead, follow [Fitting the coefficients](#fitting-the-coefficients) first and skip the copy. `generate_params.py` appends to an existing `--dat` file, so delete an old file before writing it again.

| Coefficient file in `experiments/results/` | Contents | Written by |
|---|---|---|
| `toy64_lb_<setting>_alp_alpcoef/alp_train.jsonl` | ALP coefficients of the illustrative settings | F1 |
| `toy64_lb_<setting>_alp_alpcoef/po_train.jsonl` | PO coefficients of the illustrative settings | F2 |
| `toy_scaled/alp_train.jsonl` | ALP coefficients of the three instance sizes | F1 |
| `toy_scaled_alp_penalty/alp_penalty_n<size>.jsonl` | The same ALP coefficients, one file per instance size | F1 |
| `toy_scaled_alp/` | PO coefficients of the three instance sizes | F3 |
| `cs_alp_train/alp_penalty.jsonl` | ALP coefficients of the case study | F1 |

**1. Lower bounds of Table `tab:lb_gap_partial_relaxation`** (`table_toy64_lb_eval_po.dat`, `table_toy64_capacity_lb_eval_po.dat`)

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

**2. Policies and bounds of Table `tab:policy_performance_scaling`** (`table_toy_scaled.dat`, `table_toy_scaled_po_policy.dat`)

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

**3. Case study** (`table_alp_steady_state.dat`, `table_cs_partial_ir.dat`)

The partial-information relaxation file needs the results of `table_alp_steady_state.dat`, so run that file (Step 2) before the last command.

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

**4. Case-study replication** (`table_saure_ejor_replication_2048.dat`)

```bash
python generate_params.py eval case_study_ejor_replication --policies row_gen_alp,myopic --paths 2048 --warm-up 750 \
  --eval-proposal '{"type": "fixed", "max_length": 749}' --skip-ir \
  --alp-policy-coefficients experiments/results/cs_alp_train/alp_penalty.jsonl \
  --penalty-coefficients experiments/results/cs_alp_train/alp_penalty.jsonl \
  --penalty-function absorption_alp_penalty --name cs_saure_replication_2048 --groups 998 \
  --dat commands/table_saure_ejor_replication_2048.dat
```

With the coefficients in `data/coefficients/`, these commands write the command files of the paper byte for byte, except `table_alp_steady_state.dat` and `table_cs_partial_ir.dat`, which an earlier version of the generator wrote: there the instances, sample paths, seeds and coefficients are the same, but the record ids (`uid`) and some labels differ.

#### Fitting the coefficients

Each training command file must be run (Step 2) before the next command that reads its results. A rerun reproduces the coefficients up to the tolerances of Gurobi, so the tables can differ slightly from the paper.

**F1. ALP coefficients** (`table_toy64_train_alp.dat`, `table_toy_train_alp.dat`, `table_cs_train_alp.dat`)

```bash
for item in occupancy:0.2,0.5,0.9 type1_share:0.3,0.5,0.9 type2_target:1,3,5 type1_cost:10,100,200 capacity:6,7,8; do
  e=${item%%:*}
  for v in $(echo ${item#*:} | tr ',' ' '); do
    python generate_params.py train --method alp toy64_lb_$e --variants $v --name toy64_lb_${e}_alp_alpcoef \
      --dat commands/table_toy64_train_alp.dat
  done
done
python generate_params.py train --method alp toy_scaled --dat commands/table_toy_train_alp.dat
python generate_params.py train --method alp case_study_099_occupancy_l01_scenario_256 --variants 0.5 --name cs_base \
  --dat commands/table_cs_train_alp.dat
```

After running the three files, write the ALP coefficients of the instance-scaling study and of the case study as penalty records:

```bash
python -m param_generation.alp_penalty_records toy_scaled --alp-train experiments/results/toy_scaled/alp_train.jsonl \
  --out-dir experiments/results/toy_scaled_alp_penalty
python -m param_generation.alp_penalty_records cs_alp --mutate-val 0.5 --alp-train experiments/results/cs_base/alp_train.jsonl \
  --out-dir experiments/results/cs_alp_train
```

**F2. PO coefficients of the illustrative settings** (`table_toy64_po_train.dat`, `table_toy64_capacity_po_train.dat`; sample-path seeds 420000, 420030, …, 420300)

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

The capacity settings use the same `TA`:

```bash
python generate_params.py train toy64_lb_capacity --variants 7,8 \
  --penalty-function absorption_alp_penalty --reset-init-state \
  --init-coefficients experiments/results/toy64_lb_capacity_alp_alpcoef/alp_train.jsonl \
  --policy-centering --cap-policy alp --alp-value-floor --sample-path-number 512 --workers 32 \
  --max-iterations 1500 --absolute-gap-tolerance 1e-6 --sample-paths-seed 420300 \
  --agent-args "$TA" --dat commands/table_toy64_capacity_po_train.dat
```

After running the two files, collect the PO coefficients of each setting:

```bash
for e in occupancy type1_share type2_target type1_cost capacity; do
  cat experiments/results/toy64_lb_${e}_alp/*.jsonl > experiments/results/toy64_lb_${e}_alp_alpcoef/po_train.jsonl
done
```

**F3. PO coefficients of the instance-scaling study** (`table_toy_scaled_po_train.dat`)

```bash
python generate_params.py train toy_scaled \
  --penalty-function absorption_alp_penalty \
  --init-coefficients experiments/results/toy_scaled/alp_train.jsonl \
  --policy-centering --cap-policy alp --alp-value-floor --sample-path-number 512 --sample-paths-seed 420400 \
  --workers 32 --max-iterations 1500 --absolute-gap-tolerance 1e-6 \
  --agent-args '{"current_decision_var_type": "continuous", "future_decision_var_type": "continuous", "save_path_certificates": true, "sample_path_length_proposal": {"type": "stratified_geometric", "discount_factor_proposal": 0.99, "num_strata": 256}}' \
  --dat commands/table_toy_scaled_po_train.dat
```

Its results, in `experiments/results/toy_scaled_alp/`, are read directly.

The coefficients in `data/coefficients/` come from these command files, with two written by an earlier version of the generator: `table_toy64_po_train.dat` has the same instances, seeds and options but other record ids (`uid`) and labels, and `table_cs_train_alp.dat` also sets other environment random seeds, which the ALP does not use.

### Step 2. Run the command files

Each line of a command file is one self-contained job,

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

### Step 3. Build the tables and the figure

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
* `lb_gap_partial_relaxation --records PATH ...` reads result folders or `.jsonl` files. By default it reads the five folders `experiments/results/toy64_lb_<setting>_bounds/`.
* `policy_performance_scaling --records PATH ... --po-records PATH ...` reads result folders or `.jsonl` files. By default it reads `experiments/results/toy_scaled/` and `experiments/results/toy_scaled_po_policy/`; several folders can be given, for example when the paths were run on different clusters.
* `--results-dir DIR` sets the result folder of the case-study modules. Their numbers are cached in `<result folder>/analysis_cache/`; `--refresh` rebuilds the cache from the records.

### Tests

```bash
python -m pytest test -q
```

Some tests need a Gurobi license and take several minutes.

## Ongoing Development

This code is being developed on an ongoing basis at the author's [GitHub site](https://github.com/[owner]/[repository]).

## Support

For support in using this software, submit an [issue](https://github.com/[owner]/[repository]/issues/new).
