# NEAT - NeuroEvolution of Augmenting Topologies

---

![CartPole Demo](results/cart_pole.gif)

---

## *Overview*
- This repository contains a minimal implementation of NEAT (NeuroEvolution of Augmenting Topologies) that learns a policy for the Gymnasium environment `CartPole-v1`.
- NEAT evolves network structure and weights via speciation, crossover, and mutation. Networks are evaluated by running episodes in the environment and using total reward as fitness.
- The code uses multiprocessing to evaluate genomes in parallel on Windows.

## *Configuration*
All configurable hyperparameters live in `src/config.py`.
- Task: `task` (default `CartPole-v1`)
- IO sizes: `nInp` (inputs), `nOut` (outputs)
- Experiment: `maxGen` (generations), `popSize` (population size)
- Evaluation: `nReps` (repeated evals per genome), `nPerform` (top genomes tracked)
- Speciation: `spec_thresh`, `spec_dropOffAge`, `spec_geneCoef`, `spec_weightCoef`, `connection_size_exp`, `fitness_weight`
- Operators: `prob_addConn`, `prob_addNode`, `prob_crossover`, `prob_mutConn`, `prob_newW`, `prob_enable`, `prob_disable`, `prob_initEnable`
- Selection: `select_eliteRatio`, `select_cullRatio`, `select_tournSize`
- Saving/testing: `save_mod`, `bestReps`, `nBesteval`

Tips:
- Start with smaller `popSize` and `maxGen` to validate your environment, then scale up.
- Increase `nReps` for stabler fitness at the cost of runtime.

## *File Descriptions*
- `run.py`: Entry point. Trains, tests, and finally renders the best genome.
- `src/config.py`: All experiment hyperparameters.
- `src/neat.py`: Training loop: evaluate, speciate, evolve, record stats, and test.
- `src/population.py`: Population management, speciation, and evolution steps.
- `src/species.py`: Species representation, membership, representative updates, and offspring production.
- `src/genome.py`: Genome representation, expression to weight matrix, mutation, and crossover.
- `src/innovation.py`: Tracks innovation numbers and node IDs for structural mutations.
- `src/gather_data.py`: Keeps track of strong genomes across generations and selects the best.
- `util/toposort.py`: Produces a valid topological order for feedforward evaluation.
- `util/eval.py`: Runs the expressed network inside the Gymnasium environment to compute reward.

## *Running*
Requirements: Python 3.9–3.12 on Windows. Packages: `numpy`, `gymnasium[classic-control]` (includes `pygame` for rendering).

Install and run from the repository root:

```powershell
# Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy "gymnasium[classic-control]"

# Start training, testing, and a final demo render
python .\run.py
```

- Training runs for `maxGen` generations.
- After training, the best genome is reevaluated and then rendered with a GUI window.

## *Results*
A typical successful run (your numbers may vary) looks like:

```
Initializing population.....
Initializing population...
Population initialized.
Initial population ready.
Training initiated.....
Training with up to 11 worker processes.
Generation 1/8.....
 -> Evaluating genomes.....
 -> Evaluation completed.
...
Generation 8/8.....
 -> Evaluating genomes.....
 -> Evaluation completed.
Generation 8 evaluation completed.
Training finished.
Testing initiated.....
Searching for best genome to test.....
Best genome found with fitness score: 450.1320
Testing initiated.....
Testing finished.
Best genome average score over 5 evaluations: 500.0000 (var: 0.0000)
Running genome...
Run completed with reward: 500.0
```

Notes:
- `bestReps` and `nBesteval` control repeated evaluations for mean/variance.
- Perfect CartPole is 500 in Gymnasiums `CartPole-v1` (capped episode length).

## *Windows & Multiprocessing Notes*
- Windows uses the "spawn" start method. Entry points are guarded via `if __name__ == "__main__":` in `run.py`.
- Functions used by `ProcessPoolExecutor` are defined at top level so they are picklable/importable by worker processes.
- Avoid running long training inside notebooks; use the terminal.

## *Reproducibility*
- The code supports passing a seed to training/evaluation functions, but `run.py` calls the defaults. If you need strict reproducibility, pass a fixed seed in `neat.train(seed=1234)` and `neat.test()` or wire a CLI flag.
- Gymnasiums environment dynamics can still introduce nondeterminism depending on platform and render mode.

## *Troubleshooting*
- Import errors: Activate the venv and ensure packages are installed.
- Rendering issues: Ensure `gymnasium[classic-control]` is installed and that you are in a desktop session (not headless).
- Multiprocessing hangs: Run from repo root with `python .\run.py`. Ensure no code is executed at import time except under `if __name__ == "__main__":`.
- API mismatch: This project uses Gymnasium (successor to `gym`). If both are installed, prefer Gymnasium.

## *Conclusion*
This codebase provides a compact, readable NEAT baseline that can solve `CartPole-v1` and serves as a foundation for experimenting with NEAT hyperparameters and operators. Extend it by:
- Logging and plotting fitness across generations.
- Saving/loading checkpoints of the best genomes.
- Trying different environments or reward shaping.
- Adding recurrent connections or more complex mutation operators.
