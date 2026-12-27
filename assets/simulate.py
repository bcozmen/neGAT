"""Run neGAT and record what the README figures need.

    python assets/simulate.py run.npz --steps 300000 --seed 0
"""
import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from negat import PhysicsEngine

CYCLE = 200                                   # steps per environmental season
CLIP = 2 * CYCLE                              # steps kept at each milestone
MILESTONES = (400, 2_000, 10_000, 50_000)     # then every 50k steps


def simulate(path, steps, seed, agents):
    torch.manual_seed(seed)
    model = PhysicsEngine(num_agents=agents, device="cpu")
    body = slice(model.n_env_inputs, model.n_env_inputs + agents)
    recent, clips = deque(maxlen=CLIP), {}

    for step in range(1, steps + 1):
        with torch.no_grad():
            model.forward()
        recent.append(model.V[body, :3].numpy().astype("f4"))   # x, y, energy
        if step in MILESTONES or step % 50_000 == 0:
            clips[f"clip_{step}"] = np.stack(recent)
            np.savez_compressed(path, deaths=np.array(model.deaths_over_time, "i4"),
                                energy=np.array(model.avg_energy, "f4"),
                                queries=model.q.numpy(), **clips)
            print(step, np.mean(model.deaths_over_time[-CLIP:]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path")
    cli.add_argument("--steps", type=int, default=300_000)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--agents", type=int, default=512)
    a = cli.parse_args()
    simulate(a.path, a.steps, a.seed, a.agents)
