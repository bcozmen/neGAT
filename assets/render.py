"""Draw the README figures from runs recorded by simulate.py.

    python assets/render.py run0.npz run1.npz ...      # first run supplies the maps
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
CYCLE = 200

BG, PANEL, INK, MUTED, GRID = "#0f1218", "#151a23", "#eef1f6", "#9aa4b5", "#2a3140"
BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
FIELD = LinearSegmentedColormap.from_list("field", ["#11151d", "#1d2634", "#14506b", "#1f8fa8"])
ENERGY = LinearSegmentedColormap.from_list("energy", ["#7a2c0c", "#e76624", "#ffb35c", "#fff1cf"])

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 11,
    "axes.titlesize": 12, "axes.titlecolor": INK,
})


# ---- the world, exactly as PhysicsEngine._apply_physics scores it ----

def energy_field(step, n=300):
    """Energy an uncrowded agent gains or loses in one step, at every position."""
    y, x = np.mgrid[0:1:n * 1j, 0:1:n * 1j]
    target = 0.5 + 0.25 * np.sin(2 * np.pi * step / CYCLE)
    r = np.hypot(x - 0.5, y - 0.5)
    ring = np.where((r >= 0.30) & (r <= 0.45), 0.10, -0.15)
    return np.clip(0.2 - 2 * np.abs(y - target), -0.2, 0.2) + ring - 0.1


def draw_world(ax, step):
    field = energy_field(step)
    image = ax.imshow(field, extent=(0, 1, 0, 1), origin="lower", cmap=FIELD,
                      vmin=-0.45, vmax=0.2, interpolation="bilinear")
    for r in (0.30, 0.45):
        ax.add_patch(Circle((0.5, 0.5), r, fill=False, ec=MUTED, lw=0.8, ls=(0, (4, 4)), alpha=0.6))
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], aspect="equal")
    return image


def draw_agents(ax, frame, size=9):
    return ax.scatter(frame[:, 0], frame[:, 1], c=frame[:, 2], cmap=ENERGY,
                      vmin=0, vmax=1, s=size, lw=0, zorder=3)


def energy_bar(fig, mappable, axes, label="agent energy", **kw):
    bar = fig.colorbar(mappable, ax=axes, shrink=0.75, pad=0.02, aspect=28, **kw)
    bar.set_label(label)
    bar.outline.set_visible(False)
    return bar


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


# ---- data access ----

def milestones(run):
    return sorted(int(k[5:]) for k in run.files if k.startswith("clip_"))


def frame_at(run, milestone, phase):
    """Population during the last recorded season before `milestone`."""
    clip = run[f"clip_{milestone}"]
    return clip[len(clip) - CYCLE + phase - 1]        # clip[-1] is step == milestone, phase 0


def per_season(series):
    n = len(series) // CYCLE * CYCLE
    return series[:n].reshape(-1, CYCLE).mean(1)


# ---- figures ----

def world():
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), layout="constrained")
    for ax, (phase, name) in zip(axes, [(0, "signal = 0, rising"), (50, "signal = +1"),
                                        (100, "signal = 0, falling"), (150, "signal = −1")]):
        image = draw_world(ax, phase)
        ax.contour(energy_field(phase), levels=[0], extent=(0, 1, 0, 1), colors=INK, linewidths=1.4)
        ax.set_title(f"step {phase}\n{name}")
    bar = energy_bar(fig, image, axes, "energy per step")
    bar.set_ticks([-0.45, -0.2, 0, 0.2])
    save(fig, "world.png")


def evolution(run):
    marks = milestones(run)
    chosen = [marks[0], 10_000, 100_000, marks[-1]]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), layout="constrained")
    for ax, m in zip(axes, chosen):
        draw_world(ax, 50)
        dots = draw_agents(ax, frame_at(run, m, 50))
        ax.set_title(f"after {m:,} steps")
    energy_bar(fig, dots, axes)
    save(fig, "evolution.png")


def learning(runs):
    fig, (top, low) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, layout="constrained")
    for ax, key, title in [(top, "deaths", "Deaths per step"), (low, "energy", "Median agent energy")]:
        curves = [per_season(r[key] if key == "deaths" else r[key][:, 2]) for r in runs]
        n = min(map(len, curves))
        curves = np.array([c[:n] for c in curves])
        x = (np.arange(n) + 1) * CYCLE / 1000
        smooth = np.ones(25) / 25
        for c in curves:
            ax.plot(x[12:-12], np.convolve(c, smooth, "valid"), color=MUTED, lw=1, alpha=0.6)
        ax.plot(x[12:-12], np.convolve(curves.mean(0), smooth, "valid"), color=ORANGE, lw=2.4)
        ax.set_title(title, loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    top.plot([], [], color=ORANGE, lw=2.4, label=f"mean of {len(runs)} runs")
    top.plot([], [], color=MUTED, lw=1, label="individual runs")
    top.legend(frameon=False, loc="upper right", ncols=2)
    low.set_xlabel("simulation step (thousands)")
    save(fig, "learning.png")


def migration(run, stride=2, tail=7):
    marks = milestones(run)
    pair = [marks[0], marks[-1]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.1), layout="constrained")
    artists = []
    for ax, m in zip(axes, pair):
        image = draw_world(ax, 0)
        trails = ax.add_collection(LineCollection([], colors=ORANGE, lw=0.7, alpha=0.35, zorder=2))
        artists.append((run[f"clip_{m}"], image, trails, draw_agents(ax, frame_at(run, m, 1), 10)))
        ax.set_title(f"after {m:,} steps")
    energy_bar(fig, artists[0][3], axes)

    def update(phase):
        for clip, image, trails, dots in artists:
            t = len(clip) - CYCLE + phase
            path = clip[t - tail:t + 1, :, :2]
            hops = np.stack([path[:-1], path[1:]], 2).reshape(-1, 2, 2)
            trails.set_segments(hops[np.hypot(*(hops[:, 1] - hops[:, 0]).T) < 0.12])   # skip respawns
            image.set_data(energy_field(phase + 1))
            dots.set_offsets(clip[t, :, :2])
            dots.set_array(clip[t, :, 2])

    FuncAnimation(fig, update, frames=range(0, CYCLE, stride)).save(
        OUT / "migration.gif", PillowWriter(fps=15), dpi=90)
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    ax.set(xlim=(0, 13), ylim=(0.9, 5.9), aspect="equal")
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=PANEL, ec=color, lw=1.8, zorder=2))
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center", weight="bold", zorder=3)
        ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center", color=MUTED,
                fontsize=10, linespacing=1.5, zorder=3)

    def arrow(a, b, color=MUTED, bend=0.0, **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, color=color, lw=1.8,
                                     connectionstyle=f"arc3,rad={bend}", zorder=1, **kw))

    box(0.2, 3.7, 2.5, 1.3, "Environment node", "seasonal signal\nsin(2πt / 200)", BLUE)
    box(0.2, 1.7, 2.5, 1.3, "Agent input node", "x, y, energy, crowding", BLUE)

    box(3.9, 3.7, 3.1, 1.3, "Evolved queries  q", "one genome per agent\nattention α  ·  sign ±", ORANGE)
    box(3.9, 1.7, 3.1, 1.3, "Shared message MLP", "one network, 4 heads\nsame for every agent", AQUA)

    box(8.2, 2.7, 2.1, 1.3, "Output node", "movement\nΔx, Δy", BLUE)
    box(11.1, 2.7, 1.7, 1.3, "Physics", "move, then\ngain or lose\nenergy", MUTED)

    for y in (4.35, 2.35):
        arrow((2.7, y), (3.9, y))
        arrow((7.0, y), (8.2, 3.35 + (y - 3.35) * 0.3))
    arrow((2.7, 4.1), (3.9, 2.6)); arrow((2.7, 2.6), (3.9, 4.1))
    arrow((10.3, 3.35), (11.1, 3.35))
    arrow((9.8, 4.0), (8.7, 4.0), BLUE, bend=1.3)
    ax.text(9.25, 4.9, "recurrent self-edge", ha="center", color=MUTED, fontsize=10)

    for path, color, label, at in [
        ([(11.95, 2.7), (11.95, 1.1), (1.45, 1.1), (1.45, 1.7)], BLUE, "new position, energy, crowding", (6.5, 1.27)),
        ([(11.95, 4.0), (11.95, 5.4), (5.45, 5.4), (5.45, 5.0)], ORANGE,
         "energy ≤ 0:  replaced by a mutated copy of a random survivor's queries", (8.7, 5.55))]:
        ax.plot(*zip(*path[:-1]), color=color, lw=1.8, zorder=0, solid_joinstyle="round")
        arrow(path[-2], path[-1], color, shrinkA=0)
        ax.text(*at, label, ha="center", color=MUTED, fontsize=10)
    save(fig, "architecture.png")


if __name__ == "__main__":
    runs = [np.load(p) for p in sys.argv[1:]]
    architecture()
    world()
    evolution(runs[0])
    learning(runs)
    migration(runs[0])
