"""Look at the raw active_matter data: file structure, (alpha, zeta) coverage, and a few pictures.

Usage: python scripts/peek_data.py [--out results/data_peek] [--fig-dir report/figures/data_peek]
                                   [--traj 0] [--frame 40] [--window-start 20]

Read-only. Needs THE_WELL_DATA_DIR (the folder that contains active_matter/data/{train,valid,test}).
Labels alpha and zeta are read only to name and arrange the pictures; nothing is trained here.

Writes to --out (small text, committed; the GIF is git-ignored and shared through the team Drive):
  summary.txt               structure of one train file, trajectories per (alpha, zeta) for each split,
                            and the exact linear identities between channels (checked on all splits)
  param_grid.csv            the same counts, one row per (split, alpha, zeta)
  trajectory.gif            concentration and |velocity| of one trajectory, all frames
Writes to --fig-dir (report figures, ICML text width):
  channels.png              all 11 loader channels of one frame
  training_window.png       one (context, target) window as the JEPA loader cuts it
  grid_fixed_zeta.png       |velocity| at --frame, middle zeta, every alpha (one shared color scale)
  grid_fixed_alpha.png      |velocity| at --frame, middle alpha, every zeta (same color scale)

|velocity| = sqrt(velocity_x^2 + velocity_y^2) is computed here; it is not one of the 11 channels.
The trajectory, the structure dump, the channel panel and the window all use the train file at the
middle (alpha, zeta), trajectory --traj. Pictures show raw 256 x 256 fields, before the loader's
resize to 224 and normalization.
"""

import argparse
import csv
import io
import os
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from analysis.plots import SLOTS, STYLE

SPLITS = ("train", "valid", "test")
FIELD_GROUPS = ("t0_fields", "t1_fields", "t2_fields")  # loader channel order (physics_jepa/data.py)
GIF_LIMIT_BYTES = 5 * 1024 * 1024
CONTEXT_COLOR, TARGET_COLOR = SLOTS[0], SLOTS[1]
TEXT_WIDTH = 6.75  # inches, ICML two-column text width
FIG_DPI = 200

Key = tuple[float, float]  # (alpha, zeta)


def h5_files(split_dir: Path) -> list[Path]:
    return sorted(list(split_dir.glob("*.h5")) + list(split_dir.glob("*.hdf5")))


def params_of(f: h5py.File) -> Key:
    """(alpha, zeta) of a file, from its scalars group (the values the probes use as labels)."""
    return round(float(f["scalars/alpha"][()]), 6), round(float(f["scalars/zeta"][()]), 6)


def scan_splits(data_dir: Path) -> dict[str, dict[Key, list[tuple[Path, int]]]]:
    """split -> (alpha, zeta) -> [(file, number of trajectories in it)]."""
    index: dict[str, dict[Key, list[tuple[Path, int]]]] = {}
    for split in SPLITS:
        index[split] = defaultdict(list)
        for path in h5_files(data_dir / split):
            with h5py.File(path, "r") as f:
                index[split][params_of(f)].append((path, int(f["t0_fields/concentration"].shape[0])))
    return index


def channel_names(f: h5py.File) -> list[str]:
    """One name per loader channel (11 for active_matter), built from the file's own metadata:
    each group's field_names attribute and the spatial_dims of the dimensions group,
    e.g. velocity_x, D_xy. Order matches WellDatasetForJEPA."""
    dims = [str(d) for d in f["dimensions"].attrs["spatial_dims"]]
    names = []
    for group in FIELD_GROUPS:
        if group not in f:
            continue
        fields = [str(n) for n in f[group].attrs["field_names"]]
        assert fields == list(f[group].keys()), f"{group}: field_names {fields} differ from the stored order"
        for field in fields:
            comp_shape = f[group][field].shape[4:]  # () scalar, (2,) vector, (2, 2) tensor
            names += [field] if comp_shape == () else [
                f"{field}_{''.join(dims[i] for i in idx)}" for idx in np.ndindex(*comp_shape)
            ]
    return names


def structure_lines(path: Path) -> list[str]:
    """Every group and dataset of one file with shapes and attributes, then the 11 channels and the labels."""
    lines = [f"File: {path.name}", "", "Root attributes:"]
    with h5py.File(path, "r") as f:
        lines += [f"  {k} = {v}" for k, v in f.attrs.items()]
        lines += ["", "Groups and datasets:"]

        def visit(name: str, obj: h5py.Group | h5py.Dataset) -> None:
            attrs = ", ".join(f"{k}={v}" for k, v in obj.attrs.items())
            if isinstance(obj, h5py.Dataset):
                value = f" = {obj[()]}" if obj.shape == () else ""
                lines.append(f"  {name:<34} {str(obj.shape):<26} {obj.dtype}{value}  [{attrs}]")
            else:
                lines.append(f"  {name + '/':<34} [{attrs}]")

        f.visititems(visit)
        names = channel_names(f)
        alpha, zeta = params_of(f)
        n_traj, n_t, h, w = f["t0_fields/concentration"].shape
    lines += ["", f"Channels ({len(names)}, loader order):"]
    lines += [f"  {i:>2}  {n}" for i, n in enumerate(names)]
    lines += ["", f"alpha = {alpha:g}, zeta = {zeta:g}; {n_traj} trajectories x {n_t} frames x {h} x {w}"]
    return lines


def table_lines(index: dict[str, dict[Key, list[tuple[Path, int]]]]) -> list[str]:
    """Trajectories per (alpha, zeta): one alpha x zeta table per split, then all splits together."""
    keys = {k for split in SPLITS for k in index[split]}
    alphas, zetas = sorted({a for a, _ in keys}), sorted({z for _, z in keys})
    counts = {s: {k: sum(n for _, n in v) for k, v in index[s].items()} for s in SPLITS}
    counts["all"] = {k: sum(counts[s].get(k, 0) for s in SPLITS) for k in keys}
    lines = [f"Trajectories per (alpha, zeta): {len(alphas)} alpha x {len(zetas)} zeta, '.' = none"]
    for split in (*SPLITS, "all"):
        files = sum(len(v) for v in index[split].values()) if split != "all" else None
        total = sum(counts[split].values())
        lines += ["", f"[{split}] {total} trajectories" + (f" in {files} files" if files is not None else "")]
        lines.append("alpha \\ zeta " + "".join(f"{z:>6g}" for z in zetas) + "   sum")
        for a in alphas:
            row = [counts[split].get((a, z), 0) for z in zetas]
            lines.append(f"{a:>12g} " + "".join(f"{c if c else '.':>6}" for c in row) + f"{sum(row):>6}")
    return lines


def write_csv(index: dict[str, dict[Key, list[tuple[Path, int]]]], out: Path) -> None:
    with open(out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "alpha", "zeta", "files", "trajectories"])
        for split in SPLITS:
            for (a, z), entries in sorted(index[split].items()):
                writer.writerow([split, a, z, len(entries), sum(n for _, n in entries)])


def speed(velocity: np.ndarray) -> np.ndarray:
    """velocity: (..., H, W, 2) -> |v|: (..., H, W)."""
    return np.sqrt((velocity.astype(np.float64) ** 2).sum(axis=-1))


def load_trajectory(path: Path, traj: int) -> tuple[np.ndarray, np.ndarray]:
    """-> concentration (T, H, W) and |velocity| (T, H, W) of one trajectory."""
    with h5py.File(path, "r") as f:
        conc = f["t0_fields/concentration"][traj].astype(np.float64)
        vel = f["t1_fields/velocity"][traj]
    return conc, speed(vel)


def robust_range(x: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> tuple[float, float]:
    """Percentile color limits so a few extreme pixels do not wash out the image."""
    return float(np.percentile(x, lo)), float(np.percentile(x, hi))


def render(fig: plt.Figure) -> Image.Image:
    """Matplotlib figure -> RGB image."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=fig.dpi)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def make_gif(conc: np.ndarray, spd: np.ndarray, key: Key, label: str, out: Path) -> None:
    """conc, spd: (T, H, W). Side-by-side animation with fixed color limits over the whole trajectory,
    so a field that decays over time fades; each panel title gives that frame's spatial std."""
    c_lim, s_lim = robust_range(conc), (0.0, robust_range(spd)[1])
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 3.0), dpi=100)
    fig.subplots_adjust(left=0.02, right=0.9, top=0.8, bottom=0.03, wspace=0.35)
    ims, titles = [], []
    for ax, x, lim, cmap in ((axes[0], conc, c_lim, "viridis"), (axes[1], spd, s_lim, "magma")):
        ims.append(ax.imshow(x[0], cmap=cmap, vmin=lim[0], vmax=lim[1], origin="lower", interpolation="nearest"))
        titles.append(ax.set_title(""))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        fig.colorbar(ims[-1], ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(f"alpha = {key[0]:g}, zeta = {key[1]:g}   ({label})", y=0.97)
    counter = fig.text(0.5, 0.885, "", ha="center", va="center")
    frames = []
    for t in range(len(conc)):
        ims[0].set_data(conc[t])
        ims[1].set_data(spd[t])
        titles[0].set_text(f"concentration (std {conc[t].std():.4f})")
        titles[1].set_text(f"|velocity| (std {spd[t].std():.3f})")
        counter.set_text(f"frame {t} / {len(conc) - 1}")
        frames.append(render(fig).quantize(colors=256, dither=Image.Dither.NONE))
    plt.close(fig)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=120, loop=0, optimize=True)
    if out.stat().st_size >= GIF_LIMIT_BYTES:
        raise RuntimeError(f"{out} is {out.stat().st_size / 2**20:.1f} MB, over the 5 MB limit")


def frame_speed(path: Path, traj: int, frame: int) -> np.ndarray:
    """-> |velocity| (H, W) of one frame."""
    with h5py.File(path, "r") as f:
        return speed(f["t1_fields/velocity"][traj, frame])


def frame_channels(path: Path, traj: int, frame: int) -> np.ndarray:
    """-> every loader channel of one frame: (C, H, W), C = 11 for active_matter, in channel_names order."""
    parts = []
    with h5py.File(path, "r") as f:
        for group in FIELD_GROUPS:
            if group not in f:
                continue
            for field in f[group].attrs["field_names"]:
                x = f[group][str(field)][traj, frame]  # (H, W, *components)
                parts.append(x.reshape(*x.shape[:2], -1))  # (H, W, n_components), row-major like np.ndindex
    return np.moveaxis(np.concatenate(parts, axis=-1), -1, 0).astype(np.float64)


IDENTITIES = ("D_xy = D_yx", "E_xy = E_yx", "D_xx + D_yy = concentration", "E_xx + E_yy = 0")


def identity_residuals(index: dict[str, dict[Key, list[tuple[Path, int]]]], step: int) -> dict[str, float]:
    """Max |left - right| of each linear identity between channels (IDENTITIES), over every step-th frame
    of every trajectory in every split."""
    worst = dict.fromkeys(IDENTITIES, 0.0)
    for split in SPLITS:
        for entries in index[split].values():
            for path, _ in entries:
                with h5py.File(path, "r") as f:
                    c = f["t0_fields/concentration"][:, ::step].astype(np.float64)  # (N, T', H, W)
                    d = f["t2_fields/D"][:, ::step].astype(np.float64)  # (N, T', H, W, 2, 2)
                    e = f["t2_fields/E"][:, ::step].astype(np.float64)
                for name, r in zip(IDENTITIES, (d[..., 0, 1] - d[..., 1, 0], e[..., 0, 1] - e[..., 1, 0],
                                                d[..., 0, 0] + d[..., 1, 1] - c, e[..., 0, 0] + e[..., 1, 1])):
                    worst[name] = max(worst[name], float(np.abs(r).max()))
    return worst


def strain_rate_corr(path: Path, traj: int, frame: int) -> tuple[float, float]:
    """Pearson correlation of (E_xx, E_xy) with the symmetric velocity gradient
    (dv_x/dx, (dv_x/dy + dv_y/dx) / 2) from periodic central differences, on one frame. Axis 0 of a
    field is x, axis 1 is y (the dataset's spatial_dims order)."""
    with h5py.File(path, "r") as f:
        v = f["t1_fields/velocity"][traj, frame].astype(np.float64)  # (H, W, 2)
        e = f["t2_fields/E"][traj, frame].astype(np.float64)  # (H, W, 2, 2)
        dx = float(np.diff(f["dimensions/x"][:2])[0])

    def grad(a: np.ndarray, axis: int) -> np.ndarray:  # (H, W) -> (H, W)
        return (np.roll(a, -1, axis) - np.roll(a, 1, axis)) / (2 * dx)

    s_xx, s_xy = grad(v[..., 0], 0), 0.5 * (grad(v[..., 0], 1) + grad(v[..., 1], 0))
    return (float(np.corrcoef(e[..., 0, 0].ravel(), s_xx.ravel())[0, 1]),
            float(np.corrcoef(e[..., 0, 1].ravel(), s_xy.ravel())[0, 1]))


def redundancy_lines(residuals: dict[str, float], corr: tuple[float, float], step: int, n_channels: int) -> list[str]:
    return ["Channel redundancy", f"Linear identities, max residual over every {step}th frame of every trajectory "
            "in train, valid and test:"] + [f"  {k:<28} {v:.2e}" for k, v in residuals.items()] + [
        f"-> {n_channels - len(residuals)} of the {n_channels} channels are pointwise independent "
        "(concentration, velocity_x, velocity_y, D_xx, D_xy, E_xx, E_xy).",
        f"E vs symmetric velocity gradient (central differences, one frame): corr(E_xx) = {corr[0]:.4f}, "
        f"corr(E_xy) = {corr[1]:.4f}; E is a derivative of the velocity, not new information."]


def bare(ax: plt.Axes) -> None:
    """An image panel: no ticks, grid or frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def panel_axes(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    """Axes placed in inches from the figure's bottom-left corner."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes((x / fw, y / fh, w / fw, h / fh))


def channels_figure(chans: np.ndarray, names: list[str], residuals: dict[str, float], corr: tuple[float, float],
                    key: Key, frame: int, traj: int, out: Path) -> None:
    """chans: (C, H, W). One row per field (concentration + velocity, D, E), each channel on its own color
    scale: diverging and centred on 0 when the channel changes sign, sequential otherwise. The empty slot
    lists the channel identities with their measured residuals."""
    rows = [[i for i, n in enumerate(names) if n.split("_")[0] in fields]
            for fields in (("concentration", "velocity"), ("D",), ("E",))]
    cell, cbar, gap_x, gap_y, top, left = 1.15, 0.07, 0.42, 0.27, 0.3, 0.05
    fig = plt.figure(figsize=(TEXT_WIDTH, top + len(rows) * (cell + gap_y)), dpi=FIG_DPI)
    for r, idx in enumerate(rows):
        y = (len(rows) - 1 - r) * (cell + gap_y) + 0.05
        for c, i in enumerate(idx):
            x = chans[i]
            if x.min() < 0 < x.max():
                m = float(np.percentile(np.abs(x), 99.5))
                cmap, lim = "RdBu_r", (-m, m)
            else:
                cmap, lim = "viridis", robust_range(x)
            ax = panel_axes(fig, left + c * (cell + gap_x), y, cell, cell)
            im = ax.imshow(x, cmap=cmap, vmin=lim[0], vmax=lim[1], origin="lower", interpolation="nearest")
            bare(ax)
            ax.set_title(f"{i}: {names[i]}", fontsize=7, pad=2)
            cb = fig.colorbar(im, cax=panel_axes(fig, left + c * (cell + gap_x) + cell + 0.04, y, cbar, cell))
            cb.ax.tick_params(labelsize=5.5, length=2)
    note = ("Exact identities (max residual,\nall splits):\n"
            + "".join(f"  {k}  ({'exact' if v == 0 else f'{v:.0e}'})\n" for k, v in residuals.items())
            + f"so {len(names) - len(residuals)} of the {len(names)} channels are\npointwise independent.\n"
            f"E is also the symmetric velocity\ngradient (corr. {min(corr):.3f} on this frame).")
    fig.text((left + len(rows[0]) * (cell + gap_x) + 0.05) / TEXT_WIDTH,
             ((len(rows) - 1) * (cell + gap_y) + 0.05 + cell / 2) / fig.get_size_inches()[1],
             note, ha="left", va="center", fontsize=7)
    fig.suptitle(f"The {len(names)} input channels at frame {frame} "
                 f"(alpha = {key[0]:g}, zeta = {key[1]:g}, train, trajectory {traj}; raw 256 x 256)", y=0.985)
    fig.savefig(out)
    plt.close(fig)


def grid_figure(cells: list[tuple[str, np.ndarray | None]], vmax: float, title: str, out: Path) -> None:
    """cells: [(label, |v| (H, W) or None if missing)] -> one row of panels sharing the color scale [0, vmax],
    as wide as the ICML text."""
    n, gap, cbar_w, left = len(cells), 0.04, 0.5, 0.03
    cell = (TEXT_WIDTH - left - cbar_w - gap * (n - 1)) / n
    fig = plt.figure(figsize=(TEXT_WIDTH, cell + 0.52), dpi=FIG_DPI)
    im = None
    for i, (label, img) in enumerate(cells):
        ax = panel_axes(fig, left + i * (cell + gap), 0.03, cell, cell)
        bare(ax)
        ax.set_title(label, fontsize=7, pad=2)
        if img is None:
            ax.text(0.5, 0.5, "not in train", ha="center", va="center", transform=ax.transAxes)
        else:
            im = ax.imshow(img, cmap="magma", vmin=0.0, vmax=vmax, origin="lower", interpolation="nearest")
    cb = fig.colorbar(im, cax=panel_axes(fig, left + n * (cell + gap) + 0.02, 0.03, 0.07, cell))
    cb.set_label("|velocity|", fontsize=7)
    cb.ax.tick_params(labelsize=6, length=2)
    fig.suptitle(title, y=0.99)
    fig.savefig(out)
    plt.close(fig)


def window_figure(conc: np.ndarray, spd: np.ndarray, t: int, num_frames: int, n_channels: int, key: Key,
                  out: Path) -> None:
    """conc, spd: (T, H, W). Frames t .. t + 2F - 1: the first F are the context, the next F the target."""
    n = 2 * num_frames
    left, right, gap, group_gap, row_gap, bottom, top = 0.3, 0.06, 0.03, 0.16, 0.04, 0.44, 0.7
    cell = (TEXT_WIDTH - left - right - gap * (n - 2) - group_gap) / n
    fig = plt.figure(figsize=(TEXT_WIDTH, bottom + 2 * cell + row_gap + top), dpi=FIG_DPI)
    c_lim, s_lim = robust_range(conc), (0.0, robust_range(spd)[1])
    axes = [[None] * n for _ in range(2)]
    for row, (x, lim, cmap, name) in enumerate(((conc, c_lim, "viridis", "concentration"),
                                                 (spd, s_lim, "magma", "|velocity|"))):
        for i in range(n):
            xpos = left + i * (cell + gap) + (group_gap - gap if i >= num_frames else 0.0)
            ax = panel_axes(fig, xpos, bottom + (1 - row) * (cell + row_gap), cell, cell)
            ax.imshow(x[t + i], cmap=cmap, vmin=lim[0], vmax=lim[1], origin="lower", interpolation="nearest")
            bare(ax)
            if row == 0:
                ax.set_title(f"frame {t + i}", fontsize=7, pad=2)
            axes[row][i] = ax
        axes[row][0].set_ylabel(name, fontsize=7, labelpad=6)
    fw, fh = fig.get_size_inches()
    # box padding in figure fractions; the top pad clears the frame titles
    pad_x, pad_bottom, pad_top = 0.05 / fw, 0.05 / fh, 0.2 / fh
    for first, color, text in (
            (0, CONTEXT_COLOR, f"context: frames {t}-{t + num_frames - 1}  ->  encoder f  ->  predictor g"),
            (num_frames, TARGET_COLOR, f"target: frames {t + num_frames}-{t + n - 1}  ->  same encoder f "
                                       "(g must predict this embedding)")):
        tl, br = axes[0][first].get_position(), axes[1][first + num_frames - 1].get_position()
        fig.add_artist(Rectangle((tl.x0 - pad_x, br.y0 - pad_bottom), br.x1 - tl.x0 + 2 * pad_x,
                                 tl.y1 - br.y0 + pad_bottom + pad_top,
                                 fill=False, edgecolor=color, linewidth=1.6, transform=fig.transFigure))
        fig.text((tl.x0 + br.x1) / 2, tl.y1 + pad_top + 0.05 / fh, text, ha="center", va="bottom",
                 color=color, fontsize=7, fontweight="bold")
    fig.suptitle(f"One training window (alpha = {key[0]:g}, zeta = {key[1]:g}, train, start t = {t})", y=0.985)
    fig.text(0.5, 0.01,
             f"Model input: all {n_channels} channels x {num_frames} frames for the context and for the target, "
             f"resized to 224 x 224 and normalized; a window starts at every t = 0 .. {len(conc) - n} (stride 1).\n"
             "Shown here: raw 256 x 256 frames of concentration (channel 0) and "
             r"$|v| = (v_x^2 + v_y^2)^{1/2}$, computed from velocity_x and velocity_y (channels 1-2).",
             ha="center", va="bottom", fontsize=6.5, linespacing=1.4)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="active_matter")
    ap.add_argument("--out", type=Path, default=Path("results/data_peek"), help="text outputs and the GIF")
    ap.add_argument("--fig-dir", type=Path, default=Path("report/figures/data_peek"), help="report figures")
    ap.add_argument("--traj", type=int, default=0, help="trajectory index inside the chosen file")
    ap.add_argument("--frame", type=int, default=40, help="frame shown in the channel panel and the grids")
    ap.add_argument("--window-start", type=int, default=20, help="first context frame of the window figure")
    ap.add_argument("--num-frames", type=int, default=4, help="frames per context / target (dataset.num_frames)")
    ap.add_argument("--identity-step", type=int, default=8, help="frame stride of the channel identity check")
    args = ap.parse_args()

    plt.rcParams.update(STYLE)
    plt.rcParams["savefig.dpi"] = FIG_DPI
    args.out.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(os.environ["THE_WELL_DATA_DIR"]) / args.dataset / "data"

    index = scan_splits(data_dir)
    train = index["train"]
    alphas, zetas = sorted({a for a, _ in train}), sorted({z for _, z in train})
    mid_alpha, mid_zeta = alphas[len(alphas) // 2], zetas[len(zetas) // 2]
    key = (mid_alpha, mid_zeta)
    path = train[key][0][0]

    with h5py.File(path, "r") as f:
        names = channel_names(f)
    residuals = identity_residuals(index, args.identity_step)
    corr = strain_rate_corr(path, args.traj, args.frame)

    lines = (structure_lines(path) + ["", ""] + table_lines(index) + ["", ""]
             + redundancy_lines(residuals, corr, args.identity_step, len(names)))
    print("\n".join(lines))
    (args.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(index, args.out / "param_grid.csv")

    channels_figure(frame_channels(path, args.traj, args.frame), names, residuals, corr, key, args.frame,
                    args.traj, args.fig_dir / "channels.png")

    conc, spd = load_trajectory(path, args.traj)
    label = f"train, trajectory {args.traj} of {train[key][0][1]}"
    make_gif(conc, spd, key, label, args.out / "trajectory.gif")
    window_figure(conc, spd, args.window_start, args.num_frames, len(names), key,
                  args.fig_dir / "training_window.png")

    def cell(k: Key) -> np.ndarray | None:
        return frame_speed(train[k][0][0], args.traj, args.frame) if k in train else None

    by_alpha = [(f"alpha = {a:g}", cell((a, mid_zeta))) for a in alphas]
    by_zeta = [(f"zeta = {z:g}", cell((mid_alpha, z))) for z in zetas]
    shown = [img for _, img in by_alpha + by_zeta if img is not None]
    vmax = robust_range(np.stack(shown))[1]  # one scale for both grids
    grid_figure(by_alpha, vmax, f"|velocity| at frame {args.frame}, zeta = {mid_zeta:g} fixed, alpha varies "
                f"(train, trajectory {args.traj})", args.fig_dir / "grid_fixed_zeta.png")
    grid_figure(by_zeta, vmax, f"|velocity| at frame {args.frame}, alpha = {mid_alpha:g} fixed, zeta varies "
                f"(train, trajectory {args.traj})", args.fig_dir / "grid_fixed_alpha.png")

    print()
    for p in sorted([*args.out.iterdir(), *args.fig_dir.iterdir()]):
        print(f"wrote {p}  ({p.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
