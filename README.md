# Learning Sensor Selection for the Optimal Observability Problem

This repository holds the code of the BSc project *Learning Sensor Selection for the Optimal
Observability Problem with Finite-State Controllers and Sparse Graph Transformers* (Artificial
Intelligence and Data, Technical University of Denmark, 2026).

An agent walks through a map to reach a goal, but it only knows where it is when it stands on a
sensor. Given a budget of B sensors, where should they go so that the agent reaches the goal in as
few steps as possible? The project trains a graph neural network to answer this question. The network
is trained once for a family of maps and then places sensors on maps it has never seen.

## Contents

1. [How it works](#how-it-works)
2. [Installation](#installation)
3. [Quick start](#quick-start)
4. [Repository layout](#repository-layout)
5. [Training](#training)
6. [Evaluation](#evaluation)
7. [Reproducing the report](#reproducing-the-report)
8. [Tests](#tests)
9. [Benchmark code and other credits](#benchmark-code-and-other-credits)
10. [References](#references)

## How it works

The problem is the Sensor Selection Problem (SSP) of Konsta, Lluch Lafuente and Matheja [1]. This
project solves a relaxed version of it, in which the agent remembers the last sensor it has seen.

**Maps.** A map is a Markov decision process (MDP) with one goal state. Every step costs 1, and the
agent starts in a uniformly random state other than the goal. The code generates three kinds of
maps. Mazes are 2D grids with walls and 4 actions, cubes are 3D mazes with 6 actions, and Delaunay
maps are irregular graphs in which the agent picks one of 8 compass directions. Each kind also has a
slippery variant, in which a move sometimes goes in another direction.

**Oracle.** A placement S is scored by training a small finite-state controller whose memory is the
last sensor seen. The controller is trained by an exact policy gradient, which is computed with
sparse linear solves instead of sampled episodes and takes less than a second. The score is the
reward r(S) = C_full / C(S). Here C(S) is the expected cost of the trained controller, and C_full is
the expected cost when the agent can see every state. The reward lies between 0 and 1, and it is 0
when the controller can get stuck. The oracle is a local optimiser, so C(S) is the best cost it
finds and not always the true optimum. Section 6 of the report measures how close it gets.

**Network.** The map is turned into a graph with features on the nodes and edges. A network of five
layers, each of which combines a gated graph convolution (GatedGCN) [5] with the sparse attention of
Exphormer [3], gives every state a score. The sensors are placed one at a time, each on the free
state with the highest score. The features that depend on the placement are recomputed after every
sensor, so the network knows where the earlier sensors went.

**Training.** The network is trained by rollout-based policy iteration, with the oracle as the only
training signal. At each step of a placement, a few candidate sensors are tried. For each candidate
the current network completes the placement, and the oracle scores the result. The network is then
trained to rank the candidates in the order of these scores.

**Placing sensors on a new map.** The trained network places the sensors greedily, with one forward
pass per sensor and no oracle call. Rollout selection can spend k oracle calls to improve on the
greedy placement.

## Installation

The code needs Python 3.10 or newer. It has no compiled parts and does not use PyTorch Geometric,
since the graph operations are written in plain PyTorch.

```bash
python -m venv .venv
source .venv/bin/activate            # on Windows .venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is optional. The network is small, and most of the time goes to the oracle, which runs on CPU
cores. To use a GPU, first install the PyTorch build that matches your CUDA version
(see [pytorch.org](https://pytorch.org/get-started/locally/)) and then run the command above.

`requirements.txt` gives the oldest versions the code should need. It was tested with the versions
below. If a newer version breaks something, install exactly these.

| Package | Tested version |
|---|---|
| Python | 3.13 |
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| torch | 2.14.1 |
| PyYAML | 6.0.3 |
| matplotlib | 3.11.2 |
| pytest | 9.1.1 |

**Before running anything.** Run all commands from the repository root. The examples use bash
syntax, and on Windows Git Bash runs them as written. The oracle runs in a pool of worker processes,
by default one for every CPU core but one. Each worker may start one BLAS thread per core, which can
run out of memory on a machine with many cores. Limit every process to one BLAS thread first.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

For the same reason, run the scripts that score many maps one at a time.

## Quick start

This trains a network for two iterations on small cubes. It takes about half a minute and writes
the run to `Results/quick_test`.

```bash
python -m Main.Train.Train --name quick_test --eval_epoch 1 --set seed=0 iterations=2 \
    episodes_per_iter=8 eval_maps=5 final_eval_maps=5 eval_k=5 final_eval_k=10 oracle_workers=2 \
    instances.topology=cube "instances.sizes=[2,3]" "instances.size_weights=[1,1]"
```

The trained network can then place sensors on a single map.

```bash
python -m Main.tests.Evaluate_map cube3:13@2 --budget 3 --checkpoint Results/quick_test/best.pt
python -m Main.Sensor_selection.rollout_selection cube3:13@2 --budget 3 -k 10 \
    --checkpoint Results/quick_test/best.pt
```

The first command samples placements from the network and ranks them by the oracle's cost. The
second runs rollout selection with 10 oracle calls. `cube3:13@2` is a 3×3×3 cube with its goal in
state 13, generated from seed 2 (see [Map names](#map-names)). After only two iterations the network
places sensors poorly, so these commands only show that everything runs.

## Repository layout

```
Main/
  Finite_state_controller/   the oracle
    environment.py           MDP and SSP (an MDP with sensors)
    agent.py                 finite-state controller, its exact cost, policy-gradient training, pruning
  Sensor_selection/          the network and its input
    mdp_graph.py             turns an MDP into a graph with node and edge features
    drift.py                 drift features, where a fixed action or a trained controller leads the agent
    extra_features.py        optional features, such as the optimal actions and atomic groups
    feature_groups.py        the six feature groups of the report
    graph.py, encoders.py    graph and batch containers, linear feature encoders
    MPNN.py                  GatedGCN layer
    Attention.py             Exphormer attention over graph, expander and virtual-node edges
    transforms.py            random expander graphs built from Hamiltonian cycles
    Exphormer.py             the full network, and saving and loading of checkpoints
    rollout_selection.py     rollout selection with k oracle calls
  maps/
    MDP_Generator.py         random mazes, cubes and Delaunay maps, optionally slippery
    worlds.py                line, grid and comb-shaped maze of the earlier benchmarks
    benchmark_maps.py        reads the benchmark configurations into maps
  Train/
    Train.py                 training loop, map sampling, oracle worker pool and cache
    Evaluate_update.py       test on fixed maps during training
  tests/
    Evaluate_map.py          placements sampled from a network on one map
    Evaluate_runs.py         several runs on their fixed test maps
    Compare_methods.py       random placements, the network and the best known placement
    FSC_local_optimum.py     how close the oracle gets to the best controller
    Paper_benchmark.py       the benchmarks of earlier work
    test_*.py                unit tests (pytest)
configs/config.yaml          default training parameters
benchmark/                   code of earlier work, not included (see below)
Results/                     written by the scripts, not tracked by git
```

## Training

`Main/Train/Train.py` trains one network. It reads its parameters from `configs/config.yaml`, and
`--set` changes single parameters. Values are read as JSON, and nested parameters are written with
dots.

```bash
python -m Main.Train.Train --name my_run --set seed=0 iterations=20 instances.topology=delaunay
```

| Option | Meaning |
|---|---|
| `--config FILE` | YAML or JSON file with the parameters. The default is `configs/config.yaml`. |
| `--set NAME=VALUE ...` | Changes single parameters, for example `lr=1e-4` or `model.dim_hidden=64`. |
| `--name NAME` | Writes the run to `Results/NAME`. If that folder exists, the run goes to `Results/NAME_2` and so on. |
| `--eval_epoch N` | Tests the network on fixed maps after every iteration, with rollout selection every N iterations and after the last one. Without this option the config's `eval_every` decides, and its default 0 means no test. |

### Environments

The kind of map is set under `instances`.

| Environment | Settings |
|---|---|
| Maze | `instances.topology=maze`, which is the default |
| Cube | `instances.topology=cube "instances.sizes=[2,3,4,5]" "instances.size_weights=[1,1,1,1]"` |
| Delaunay | `instances.topology=delaunay` |
| Slippery variant | add `instances.action_prob.mean=0.8 instances.action_prob.std=0.1 instances.action_prob.alpha=1.0` |

Cubes get smaller sizes because they draw three side lengths instead of two.

### Feature groups

The report compares six groups of input features. The command
`python -m Main.Sensor_selection.feature_groups GROUP` prints the settings of a group in the form
that `--set` takes.

```bash
python -m Main.Train.Train --name maze_atomic --set seed=0 instances.topology=maze \
    $(python -m Main.Sensor_selection.feature_groups atomic)
```

| Group | Features |
|---|---|
| `minimum` | goal and sensor indicators, the number of sensors left, and the transition probabilities on the edges |
| `basic` | `minimum`, the share of the budget left and the distance to the nearest sensor |
| `extensive` | `basic`, the optimal cost under full observability and return probabilities |
| `atomic` | `basic`, the optimal actions, the atomic distinguishability groups of [2] and the optimal cost |
| `drift` | `extensive` and where each fixed action leads the agent |
| `maximum` | every feature, including a controller trained on each map without sensors |

The report recommends `atomic`. It did as well as `maximum` in every environment, without the cost
of training a controller for every map. Without a group's settings, the network reads the fixed
features of the pool, including those of a controller trained on each map, and none of the optional
ones.

### Parameters

The parameters in `configs/config.yaml` are grouped below.

**Training loop**

| Parameter | Meaning |
|---|---|
| `iterations` | Number of training iterations. |
| `episodes_per_iter` | Problems per iteration. A problem is a map and a budget. |
| `k`, `m` | Candidates per step. These are the `k` free states that the network ranks highest and `m` random others. |
| `eval_all_threshold` | When this many free states or fewer are left, every free state is a candidate. |
| `beta` | Probability that a placement follows the network's own choice instead of the best candidate. |
| `tau` | Temperature of the target distribution over the candidates. |
| `std_min` | Steps whose candidate rewards have a standard deviation below this are skipped. |
| `buffer_iters` | The network is fitted on the samples of this many of the latest iterations. |
| `train_epochs`, `batch_size` | Passes over the samples in each iteration, and the batch size. |
| `lr`, `lr_target`, `lr_drop_start` | The learning rate stays at `lr` for the first share `lr_drop_start` of the iterations and then falls linearly to `lr_target`. |
| `weight_decay`, `grad_clip` | Weight decay of AdamW, and the largest gradient norm. |
| `seed`, `expander_seed` | Random seeds of the run and of the expander graphs. A `seed` of `None` draws a new seed, and an `expander_seed` of `None` takes the value of `seed`. |
| `oracle_workers` | Oracle processes. `null` means one for every CPU core but one. |
| `oracle_cache_path`, `test_cache_path` | SQLite files that cache the oracle's costs, relative to `Main/Train`. |

**Test during training**

| Parameter | Meaning |
|---|---|
| `test_seed` | Seed of the fixed test maps. Every run with the same `instances` settings gets the same maps. |
| `eval_every` | The same as `--eval_epoch`. 0 means no test. |
| `eval_maps`, `eval_k` | Test maps after each iteration, and the oracle calls of rollout selection. |
| `final_eval_maps`, `final_eval_k` | The same for the final test after the last iteration. |

**Maps** (`instances`)

| Parameter | Meaning |
|---|---|
| `topology` | `maze`, `cube` or `delaunay`. |
| `sizes`, `size_weights` | Side lengths and how often each is drawn. A maze draws two sides and a cube three. A Delaunay map gets as many states as a maze of the drawn sides. |
| `goal` | List of goals to draw from, each `random`, `center` or a state number. |
| `wall_prob` | Share of walls, drawn from a normal distribution with `mean` and `std` and clipped to [`min`, `max`]. For Delaunay maps it is the share of removed edges. |
| `budget_exponent` | The budget is B = n^e, rounded, for a map with n states, where e is drawn from a normal distribution with `mean` and `std`. |
| `action_prob` | Slippery moves. The intended move succeeds with a probability drawn from a normal distribution with `mean` and `std`, and the rest is spread over the moves of the other actions with weights from a Dirichlet distribution with parameter `alpha`. |

**Oracle** (`oracle_train`)

| Parameter | Meaning |
|---|---|
| `n_iterations`, `lr` | Largest number of gradient steps, and the step size. |
| `min_improvement`, `patience` | Training stops when the best cost has improved by less than the share `min_improvement` over the last `patience` steps. |
| `prune_tau`, `prune_rounds` | After training, actions with a probability below `prune_tau` are removed if that does not raise the cost, and the controller is trained again, for at most `prune_rounds` rounds. |

All results of the report depend on these settings. The cache keeps the costs of different settings
apart, so changing them is safe but makes every cached cost useless.

**Network** (`model`)

| Parameter | Meaning |
|---|---|
| `layers`, `dim_hidden`, `n_heads`, `dropout` | Number of layers, hidden dimension, attention heads and dropout. |
| `layers_post_mp` | Layers of the MLP that turns the node embeddings into scores. |
| `exp_deg` | Number of random Hamiltonian cycles in the expander graph, which gives every node 2 × `exp_deg` expander edges. Maps with at most 10 states get a complete graph instead. |
| `num_virt_node` | Number of virtual nodes, which are connected to every node. |
| `drifts`, `extra_features`, `drop_features` | Which features the network reads. The feature groups above set these. |
| `pure_actions` | Number of actions for the features that exist once per action. `null` takes it from the topology. |

### Output of a run

Each run writes to `Results/<name>/`.

| File | Content |
|---|---|
| `config.json` | Every setting of the run. |
| `Train_stat.jsonl` | One line per iteration, with the mean greedy reward on the training problems, the loss, the oracle calls and the time taken. |
| `Test_stat.jsonl` | The tests on the fixed maps, if `--eval_epoch` is set. The last line holds the final test. |
| `best.pt` | The network of the iteration with the best mean greedy reward on the training problems. |
| `last.pt` | The network after the last iteration. |
| `best_sets.json` | The best placement found for every training problem. |

The oracle's costs are cached in `Main/Train/cache/`, keyed by the map, the sensors and the oracle
settings, so runs with the same settings reuse each other's costs. The cache can be deleted between
runs, which only makes the next run slower.

## Evaluation

Every script prints its options with `--help`.

### One map

`Main.tests.Evaluate_map` and `Main.Sensor_selection.rollout_selection` (see the
[quick start](#quick-start)) take a map name and a checkpoint. Without `--checkpoint`, they use the
newest `best.pt` under `Results`.

#### Map names

| Name | Map |
|---|---|
| `maze6:random@1` | 6×6 maze from seed 1, with the goal drawn at random |
| `maze5x8:12@4~0.31` | maze 5 wide and 8 high, goal in state 12, seed 4 and wall share 0.31 (0.5 by default) |
| `cube3:13@2` | 3×3×3 cube, goal in state 13, seed 2 |
| `delaunay40:center@3` | Delaunay map with 40 states and the goal nearest to the centre, seed 3 |
| `line15:center`, `grid5:random@2` | a line of 15 states, and a 5×5 grid without walls |
| `maze7:12@4p0.8s0.1a1.0` | slippery maze, with the `mean`, `std` and `alpha` of `action_prob` after `p`, `s` and `a` |

### Several runs

| Script | What it does | Where it writes |
|---|---|---|
| `Main.tests.Evaluate_runs RUN ...` | Scores the networks of several runs on their fixed test maps, with greedy placement, rollout selection and random placements. It compares every run with the run of the `--baseline` feature group (default `maximum`) in the same environment, paired by map. | `<run>/eval_<checkpoint>_m<maps>_k<k>.json`, and a comparison in `eval_runs/` next to the runs |
| `Main.tests.Compare_methods RUN ...` | Compares random placements, the network's greedy placement, rollout selection and the best of many sampled placements on the same maps. | `<run>/compare_methods_*`, and a summary in `compare_methods/` next to the runs |
| `Main.tests.FSC_local_optimum` | Measures how close the oracle gets to the best controller, with random restarts, longer training and, on small maps, every deterministic controller. | `Results/fsc_local_optimum/<environment>_m<maps>x<placements>_r<restarts>/` |
| `Main.tests.Paper_benchmark` | Runs a maze network on the benchmarks of [1] and [2]. Needs the benchmark code (see [below](#benchmark-code-and-other-credits)). | `<run>/paper_benchmark_k<k>.json` and `.csv` |

`RUN` is a run folder, and glob patterns such as `"Results/grp_*_maximum_s0"` work too. The scripts
read the environment from a run's `config.json` and the feature group from its name, so the runs
should be named `grp_<environment>_<group>_s<seed>` as in the report, for example
`grp_slippery_cube_atomic_s0`.

## Reproducing the report

The report's results came from the commands below. The code was cleaned up after the runs. The
cleanup removed settings that had no effect on the final runs, and also the options for continuing a
run (see below). A new run follows the same method and settings, but it is not guaranteed to
reproduce the numbers to the last digit.

**Training (Sections 5.4 and 8).** The report trained 36 networks, one for each of the 6
environments and 6 feature groups, all with seed 0 and `--eval_epoch 1000`. This tests the greedy
placement on 100 fixed maps after every iteration, and the final test after the last iteration uses
1000 maps and k = 100. The `atomic` network on cubes, for example, was trained with this command.

```bash
python -m Main.Train.Train --name grp_cube_atomic_s0 --eval_epoch 1000 --set seed=0 iterations=20 \
    oracle_workers=7 instances.topology=cube "instances.sizes=[2,3,4,5]" "instances.size_weights=[1,1,1,1]" \
    $(python -m Main.Sensor_selection.feature_groups atomic)
```

Each run had 8 CPU cores and one V100 GPU on the DTU HPC cluster and took between 6 and 24 hours.
The runs had 20 or 30 iterations, and most were later continued to 30 iterations (Sections 5.4 and
8.1 of the report). The continuation used two options of `Train.py`, `init_weights` and
`start_iteration`, which were removed in the cleanup. They are still in commit `106f631`, together
with the job script `job/finish_30.sh`.

**Oracle (Section 6).** This was run once per environment, with the environment's settings from the
table above and the `maximum` network of that environment.

```bash
python -m Main.tests.FSC_local_optimum --set instances.topology=maze \
    --maps 200 --placements 5 --restarts 10 --checkpoint Results/grp_maze_maximum_s0/last.pt
```

**Performance (Sections 7.1 to 7.3).** The six `maximum` networks were compared with the default
settings, which are 1000 maps, rollout selection with k = 50, 50 random placements and the best of
1000 sampled placements. The work can be split over machines with `--shard` and `--shards`, and
`--summary` then combines the parts.

```bash
python -m Main.tests.Compare_methods "Results/grp_*_maximum_s0"
```

**Benchmarks (Section 7.4).** The default settings use `Results/grp_maze_maximum_s0/best.pt`. The
report shows the greedy placement, and the script also runs rollout selection with k = 100.

```bash
python -m Main.tests.Paper_benchmark
```

**Feature groups (Section 8).** The numbers come from the final test of each run, which is the last
line of its `Test_stat.jsonl`. For the runs that were continued, the network after the last
iteration was tested again in the same way.

```bash
python -m Main.tests.Evaluate_runs "Results/grp_cube_*_s0" --maps 1000 -k 100
```

## Tests

```bash
python -m pytest Main/tests
```

The tests take about 15 seconds. They check the oracle's gradient against finite differences, the
exact cost against simulated episodes, the drift features against direct computation, and the
evaluation helpers. One test is marked as an expected failure. It documents a known weakness of the
oracle that Appendix D of the report describes. When a policy is almost deterministic, the linear
solve can return a meaningless cost that still passes its own error check.

## Benchmark code and other credits

**Benchmark code.** `Main/tests/Paper_benchmark.py` runs the trained maze network on the SSP
benchmarks of Konsta et al. [1] and Zvizdenco and Bosquetti [2]. It reads the benchmark instances
from the configuration files in the code of [2] (`dynamic_solvers/configs/Pos-SSP-config.csv` and
`PD-SSP-config.csv`) and builds the maps with `Main/maps/worlds.py`. The `Line`, `Grid` and `Maze`
classes in that file are adapted from `dynamic_solvers/builders/worlds.py` in the same code. The
solving times that the script prints for comparison are those reported in [2] for the SMT encoding
of [1] and for the improved encoding of [2].

The code of [2] is not part of this repository. `Paper_benchmark.py` expects it in the folder
`benchmark/`, which is listed in `.gitignore`.

```bash
git clone https://github.com/Zedrichu/Optimal-Observability-Problem.git benchmark
```

That repository extends the artefact of the CAV 2024 paper [1]
([alyziakonsta/Optimal-Observability-Problem](https://github.com/alyziakonsta/Optimal-Observability-Problem),
archived as [doi:10.5281/zenodo.10948053](https://doi.org/10.5281/zenodo.10948053)). Both are
published under the MIT License.

**Network code.** The network in `Main/Sensor_selection/` is adapted from the reference code of
Exphormer [3] and rewritten in plain PyTorch, without PyTorch Geometric. This concerns the attention
and virtual nodes in `Attention.py`, the expander graphs in `transforms.py` and the layer structure
in `Exphormer.py`. The Exphormer code is built on GraphGPS [4], and the GatedGCN layer [5] in
`MPNN.py` follows the GraphGPS version. Both repositories are published under the MIT License.

### License notices

`Main/maps/worlds.py` contains code adapted from the benchmark code (Copyright (c) 2024
alyziakonsta). `Main/Sensor_selection/Attention.py`, `MPNN.py`, `transforms.py` and `Exphormer.py`
contain code adapted from Exphormer and GraphGPS (Copyright (c) 2022 Ladislav Rampášek, Michael
Galkin, Vijay Prakash Dwivedi, Dominique Beaini). Both are used under the MIT License.

<details>
<summary>MIT License</summary>

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>

## References

1. A. M. Konsta, A. Lluch Lafuente and C. Matheja. What should be observed for optimal reward in
   POMDPs? In *Computer Aided Verification (CAV 2024)*, pages 373–394. Springer, 2024.
   [arXiv:2405.10768](https://arxiv.org/abs/2405.10768).
   Code at [github.com/alyziakonsta/Optimal-Observability-Problem](https://github.com/alyziakonsta/Optimal-Observability-Problem).
2. A. Zvizdenco and A. Bosquetti. Scaling observation-aware planning in uncertain domains. MSc
   thesis, Technical University of Denmark, 2026. A paper version with A. Lluch Lafuente and
   C. Matheja is [arXiv:2605.22364](https://arxiv.org/abs/2605.22364).
   Code at [github.com/Zedrichu/Optimal-Observability-Problem](https://github.com/Zedrichu/Optimal-Observability-Problem).
3. H. Shirzad, A. Velingker, B. Venkatachalam, D. J. Sutherland and A. K. Sinop. Exphormer: Sparse
   transformers for graphs. In *ICML*, 2023.
   Code at [github.com/hamed1375/Exphormer](https://github.com/hamed1375/Exphormer).
4. L. Rampášek, M. Galkin, V. P. Dwivedi, A. T. Luu, G. Wolf and D. Beaini. Recipe for a general,
   powerful, scalable graph transformer. In *NeurIPS*, 2022.
   Code at [github.com/rampasek/GraphGPS](https://github.com/rampasek/GraphGPS).
5. X. Bresson and T. Laurent. Residual gated graph ConvNets.
   [arXiv:1711.07553](https://arxiv.org/abs/1711.07553), 2017.
