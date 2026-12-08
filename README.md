<div align="center">

# AdaptFlow

### State-Anchored Modulation with Flow Matching for Offline Goal-Conditioned RL

Jaeseok Joo, Insoon Yang<br>
Seoul National University<br>
NeurIPS 2026

### [Paper](https://chasejoo.github.io/projects/adaptflow/assets/paper/AdaptFlow.pdf) &emsp; [Project page](https://chasejoo.github.io/projects/adaptflow/)

<img src="assets/adaptflow.png" width="90%">

</div>

## Overview

AdaptFlow is an offline goal-conditioned RL (GCRL) framework that instantiates
**State-Anchored Goal Conditioning (SAGC)** within an expressive conditional flow policy.
SAGC is a modulation-based goal conditioning mechanism that derives its scale and shift parameters
jointly from state and goal representations in a learned latent space:

$$
(\alpha, \beta) = G_\mathrm{mod}(\phi(s), \psi(g)), \qquad
\tilde{h} = (1 + \alpha) \odot \operatorname{LayerNorm}(h) + \beta
$$

Here, φ and ψ are the learned state and goal encoders, *h* is the embedding of a policy input,
and *G*<sub>mod</sub> is the modulation generator.

AdaptFlow is trained with three objectives, all optimized jointly:
value-aware representation learning, distillation into the critic, and policy learning with flow matching.
At inference time, a one-step policy generates actions in a single forward pass.
AdaptFlow outperforms or matches all baselines on 23 of 27 OGBench tasks.

## Installation

AdaptFlow is implemented in JAX. To install the dependencies, run:

```bash
pip install -r requirements.txt
```

The code was tested with Python 3.10, `jax 0.6.0`, `flax 0.10.5`, `ogbench 1.1.2`, `gymnasium 1.1.1`, and `numpy 2.2.5`.
`requirements.txt` installs JAX with CUDA 12 support (`jax[cuda12]`); replace it with `jax == 0.6.0` for a CPU-only setup.
OGBench datasets are downloaded automatically to `~/.ogbench/data` on first use.

## Usage

The AdaptFlow agent is implemented in [agents/adaptflow.py](agents/adaptflow.py),
and its networks, including SAGC, are in [utils/networks.py](utils/networks.py).
Here are some example commands (see [the section below](#reproducing-the-main-results) for the complete list):

```bash
# AdaptFlow on OGBench cube-double-play
python main.py --env_name=cube-double-play-v0 --agent.alpha=300 --agent.rep_reconstruction=1 --agent.rep_asymmetric=True
# AdaptFlow on OGBench humanoidmaze-large-navigate
python main.py --env_name=humanoidmaze-large-navigate-v0 --agent.discount=0.995 --agent.alpha=100 --agent.rep_reconstruction=0.1
# AdaptFlow on OGBench antmaze-large-stitch
python main.py --env_name=antmaze-large-stitch-v0 --agent.alpha=30 --agent.rep_reconstruction=0.1 --agent.actor_p_trajgoal=0.8 --agent.actor_p_randomgoal=0.2
```

Each run trains for 1M steps and evaluates the one-step policy every 100K steps on the five evaluation goals of the environment.
Metrics are logged to Weights & Biases (project `AdaptFlow`; run `wandb login` first)
and written to `train.csv` and `eval.csv` under `exp/AdaptFlow/<run_group>/<exp_name>/`.

The success rates reported in the paper are `evaluation/overall_success` averaged over the evaluations at 800K, 900K, and 1M steps
(the `evaluation/last_3` summary in Weights & Biases), further averaged over 8 random seeds (`--seed`).

## Hyperparameters

The table below maps the hyperparameters in the paper to command-line flags.
The other hyperparameters follow the default values in [agents/adaptflow.py](agents/adaptflow.py).

| Paper | Flag | Default |
|:--|:--|:--|
| Policy distillation coefficient η | `--agent.alpha` | `10` |
| Reconstruction coefficient λ | `--agent.rep_reconstruction` | `1` |
| Expectile κ | `--agent.expectile` | `0.7` |
| Discount factor γ | `--agent.discount` | `0.99` |
| Separate state and goal encoders and decoders (asymmetric setting) | `--agent.rep_asymmetric` | `False` |
| Policy goal sampling ratio | `--agent.actor_p_trajgoal`, `--agent.actor_p_randomgoal` | `1`, `0` |

The two task-specific hyperparameters are η and λ.
In the paper, we fix κ = 0.7, sweep η over {30, 100, 300}, and sweep λ over {0.1, 0.3, 1, 10, 100, 1000}.

## Reproducing the main results

We provide the command-line flags for the 27 OGBench tasks in the main results of the paper.
They follow the hyperparameters in Appendix B.3 (Tables 4 and 5).

[benchmark.sh](benchmark.sh) runs five representative tasks (the ones used in the ablation studies of the paper) with 8 random seeds.

<details>
<summary><b>Click to expand the full list of commands</b></summary>

#### antmaze

```bash
python main.py --env_name=antmaze-medium-navigate-v0 --agent.alpha=30 --agent.rep_reconstruction=0.1
python main.py --env_name=antmaze-large-navigate-v0 --agent.alpha=30 --agent.rep_reconstruction=0.1
python main.py --env_name=antmaze-giant-navigate-v0 --agent.discount=0.995 --agent.alpha=30 --agent.rep_reconstruction=0.1
python main.py --env_name=antmaze-teleport-navigate-v0 --agent.alpha=30 --agent.rep_reconstruction=0.1
python main.py --env_name=antmaze-medium-stitch-v0 --agent.alpha=30 --agent.rep_reconstruction=0.1 --agent.actor_p_trajgoal=0.8 --agent.actor_p_randomgoal=0.2
python main.py --env_name=antmaze-large-stitch-v0 --agent.alpha=30 --agent.rep_reconstruction=0.1 --agent.actor_p_trajgoal=0.8 --agent.actor_p_randomgoal=0.2
python main.py --env_name=antmaze-giant-stitch-v0 --agent.discount=0.995 --agent.alpha=30 --agent.rep_reconstruction=0.1 --agent.actor_p_trajgoal=0.8 --agent.actor_p_randomgoal=0.2
python main.py --env_name=antmaze-teleport-stitch-v0 --agent.alpha=30 --agent.rep_reconstruction=0.1 --agent.actor_p_trajgoal=0.8 --agent.actor_p_randomgoal=0.2
```

#### humanoidmaze

```bash
python main.py --env_name=humanoidmaze-medium-navigate-v0 --agent.discount=0.995 --agent.alpha=100 --agent.rep_reconstruction=0.1
python main.py --env_name=humanoidmaze-large-navigate-v0 --agent.discount=0.995 --agent.alpha=100 --agent.rep_reconstruction=0.1
python main.py --env_name=humanoidmaze-giant-navigate-v0 --agent.discount=0.995 --agent.alpha=100 --agent.rep_reconstruction=0.1
python main.py --env_name=humanoidmaze-medium-stitch-v0 --agent.discount=0.995 --agent.alpha=100 --agent.rep_reconstruction=0.3
python main.py --env_name=humanoidmaze-large-stitch-v0 --agent.discount=0.995 --agent.alpha=100 --agent.rep_reconstruction=0.1
python main.py --env_name=humanoidmaze-giant-stitch-v0 --agent.discount=0.995 --agent.alpha=100 --agent.rep_reconstruction=0.1
```

#### antsoccer

```bash
python main.py --env_name=antsoccer-arena-navigate-v0 --agent.alpha=30 --agent.rep_reconstruction=1
python main.py --env_name=antsoccer-medium-navigate-v0 --agent.alpha=30 --agent.rep_reconstruction=1
python main.py --env_name=antsoccer-arena-stitch-v0 --agent.alpha=30 --agent.rep_reconstruction=1
python main.py --env_name=antsoccer-medium-stitch-v0 --agent.alpha=30 --agent.rep_reconstruction=1
```

#### cube

```bash
python main.py --env_name=cube-single-play-v0 --agent.alpha=300 --agent.rep_reconstruction=1 --agent.rep_asymmetric=True
python main.py --env_name=cube-double-play-v0 --agent.alpha=300 --agent.rep_reconstruction=1 --agent.rep_asymmetric=True
python main.py --env_name=cube-triple-play-v0 --agent.alpha=300 --agent.rep_reconstruction=1 --agent.rep_asymmetric=True
python main.py --env_name=cube-quadruple-play-v0 --agent.alpha=300 --agent.rep_reconstruction=1 --agent.rep_asymmetric=True
```

#### scene

```bash
python main.py --env_name=scene-play-v0 --agent.alpha=100 --agent.rep_reconstruction=1 --agent.rep_asymmetric=True
```

#### puzzle

```bash
python main.py --env_name=puzzle-3x3-play-v0 --agent.alpha=100 --agent.rep_reconstruction=1000
python main.py --env_name=puzzle-4x4-play-v0 --agent.alpha=100 --agent.rep_reconstruction=1000
python main.py --env_name=puzzle-4x5-play-v0 --agent.alpha=100 --agent.rep_reconstruction=1000
python main.py --env_name=puzzle-4x6-play-v0 --agent.alpha=100 --agent.rep_reconstruction=1000
```

</details>

## Acknowledgments

This codebase is built on top of the official implementation of [FQL](https://github.com/seohongpark/fql)
and [OGBench](https://github.com/seohongpark/ogbench)'s reference implementations.

## Citation

```bibtex
@inproceedings{joo2026adaptflow,
  title     = {{AdaptFlow: State-Anchored Modulation with Flow Matching for Offline Goal-Conditioned RL}},
  author    = {Jaeseok Joo and Insoon Yang},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
