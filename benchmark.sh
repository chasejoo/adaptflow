#!/bin/bash
# AdaptFlow on five representative OGBench tasks (the tasks used in the ablation studies of the paper), 8 seeds each.
# See README.md for the commands for all 27 tasks.

SEED=(
    619 2026 888 926 555 222 42 19
)

for seed in "${SEED[@]}"; do
    python main.py --env_name=antmaze-large-navigate-v0 --agent.alpha=30 --agent.rep_reconstruction=0.1 --benchmark=True --seed="$seed"
    python main.py --env_name=humanoidmaze-medium-navigate-v0 --agent.discount=0.995 --agent.alpha=100 --agent.rep_reconstruction=0.1 --benchmark=True --seed="$seed"
    python main.py --env_name=cube-double-play-v0 --agent.alpha=300 --agent.rep_reconstruction=1 --agent.rep_asymmetric=True --benchmark=True --seed="$seed"
    python main.py --env_name=scene-play-v0 --agent.alpha=100 --agent.rep_reconstruction=1 --agent.rep_asymmetric=True --benchmark=True --seed="$seed"
    python main.py --env_name=puzzle-4x4-play-v0 --agent.alpha=100 --agent.rep_reconstruction=1000 --benchmark=True --seed="$seed"
done
