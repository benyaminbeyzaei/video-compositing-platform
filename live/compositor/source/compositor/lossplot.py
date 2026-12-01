"""Loss per epoch of the trained heads, as pictures.

    python -m compositor.lossplot        # data/camhead/loss.png and data/occlusion/loss.png

Every training run stores, per epoch, the loss on the views a head was trained on and
the loss on the places held back from it for choosing the epoch (numbers.train_all and
occlusion.train_all; under "splits" in predictions.json and scores.json). One panel per
head, all panels of a picture on one scale. The same figures are printed as a table.
Both training runs call of_run() when they end, so every run draws its own loss and
says so if a loss stopped being a number.
"""

import argparse
import json
import math
import os

import numpy as np

from . import takes as T

# Colours of the chart: two lines that stay apart for colour-blind readers too (checked
# with the palette validator of the chart guidelines), quiet axes, text in ink only.
TRAINED, HELD = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, MUTED, GRID, AXIS, WASH = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
    "#f0efec",
)
MAPS = {"Town07": "rural", "Town10HD_Opt": "city"}
STEP1 = (
    "Step 1, the head for the four numbers: loss per epoch",
    "The loss on the four numbers plus the loss on what they imply on screen, mean per view.",
)
STEP3 = (
    "Step 3, the occlusion head: loss per epoch",
    "Cross entropy of visible against hidden inside the object's complete alpha, mean per window.",
)
SOURCES = (("camhead", "predictions.json") + STEP1, ("occlusion", "scores.json") + STEP3)


def read(path):
    """The runs stored in a predictions.json or scores.json, heads for the map test
    first, then those for the places test, then the one trained on everything:
    [dict(name, history [epochs, 2] (trained on, held back), kept epoch from 1, left_out:
    training steps left out because their loss or gradient was not a number)]."""
    with open(path) as f:
        splits = json.load(f)["splits"]
    rank = lambda n: (0 if "without map" in n else 1 if "places" in n else 2, n)  # noqa: E731
    return [
        dict(
            name=n,
            history=np.array(s["history"], dtype=np.float64).reshape(-1, 2),
            kept=int(s["best_epoch"]),
            left_out=int(s.get("steps_left_out", 0)),
        )
        for n, s in sorted(splits.items(), key=lambda kv: rank(kv[0]))
    ]


def not_finite_from(history):
    """The first epoch (from 1) whose loss is not a number, or None."""
    bad = np.flatnonzero(~np.isfinite(history).all(axis=1))
    return int(bad[0]) + 1 if len(bad) else None


def called(name):
    """What a panel is headed: the run's name, with the kind of map where it is known."""
    if name.startswith("without map "):
        m = name[len("without map ") :]
        return "Without the %s map (%s)" % (MAPS[m], m) if m in MAPS else "Without map %s" % m
    return "Everything (the head in use)" if name == "everything" else name[0].upper() + name[1:]


def table(runs, log=print):
    log(
        "%-34s %6s | %-19s | %-27s | %-19s | %s"
        % ("head", "epochs", "first epoch", "kept epoch", "last finite epoch", "not finite from")
    )
    for r in runs:
        h, bad = r["history"], not_finite_from(r["history"])
        last = (bad - 1 if bad else len(h)) - 1
        pair = lambda e: "%7.4f / %7.4f" % (h[e, 0], h[e, 1]) if 0 <= e < len(h) else "-"  # noqa: E731
        log(
            "%-34s %6d | %-19s | %3d: %-22s | %3d: %-14s | %s"
            % (
                called(r["name"]),
                len(h),
                pair(0),
                r["kept"],
                pair(r["kept"] - 1),
                last + 1,
                pair(last),
                ("epoch %d" % bad if bad else "-")
                + (", %d steps left out" % r["left_out"] if r.get("left_out") else ""),
            )
        )
    log("Each pair: loss on the views trained on / on the places held back for choosing the epoch.")
    lost = [r for r in runs if not_finite_from(r["history"])]
    left = sum(r.get("left_out", 0) for r in runs)
    if lost:
        log(
            "WARNING: the loss of %d of %d heads stopped being a number; they were kept from an epoch before that."
            % (len(lost), len(runs))
        )
    if left:
        log("WARNING: %d training steps were left out because their loss or gradient was not a number." % left)


def of_run(path, title, note, log=print):
    """Table and picture of the runs stored in one predictions.json or scores.json; the
    picture is written next to it as loss.png. Returns the picture's path."""
    runs = read(path)
    log("")
    log(title)
    table(runs, log)
    out = picture(runs, os.path.join(os.path.dirname(os.path.abspath(path)), "loss.png"), title, note)
    log("picture: %s" % out)
    return out


def picture(runs, out, title, note):
    """One panel per run: the two losses against the epoch, a dot on the kept epoch, and
    where a run's loss stops being a number the rest of its panel shaded and said so."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    cols = min(3, len(runs))
    rows = math.ceil(len(runs) / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(3.75 * cols, 2.55 * rows + 1.0), sharex=True, sharey=True, squeeze=False, facecolor=SURFACE
    )
    finite = np.concatenate([r["history"][np.isfinite(r["history"])] for r in runs])
    low, high = float(finite.min()), float(finite.max())
    log_scale = low > 0 and high / low > 15.0  # a fall by more than this cannot be read on a plain scale
    epochs = max(len(r["history"]) for r in runs)
    step = next(s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if epochs / s <= 8)
    for k, ax in enumerate(axes.flat):
        ax.set_facecolor(SURFACE)
        if k >= len(runs):
            ax.set_visible(False)
            continue
        r = runs[k]
        h, bad = r["history"], not_finite_from(r["history"])
        x = np.arange(1, len(h) + 1)
        if bad:
            ax.axvspan(bad - 0.5, epochs + 0.5, color=WASH, lw=0, zorder=0)
            ax.text(
                0.97,
                0.52,
                "not a number\nfrom epoch %d" % bad,
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=8.5,
                color=INK,
            )
        for col, colour in ((0, TRAINED), (1, HELD)):
            ax.plot(x, h[:, col], color=colour, lw=1.7, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        kept = r["kept"] - 1
        if 0 <= kept < len(h) and np.isfinite(h[kept, 1]):
            ax.plot([kept + 1], [h[kept, 1]], marker="o", ms=7.5, mfc=HELD, mec=SURFACE, mew=1.6, zorder=4)
        ax.set_title(called(r["name"]), loc="left", fontsize=9.5, color=INK, pad=16)
        ax.text(
            0.0,
            1.03,
            ("kept: epoch %d of %d, held back %.3g" % (r["kept"], len(h), h[kept, 1]) if 0 <= kept < len(h) else "")
            + (", %d steps left out" % r["left_out"] if r.get("left_out") else ""),
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            color=INK2,
        )
        if k == 0:  # the lines are named once, where they end
            end = (bad - 1 if bad else len(h)) - 1
            for col, name in ((1, "held back"), (0, "trained on")):
                ax.annotate(
                    name,
                    (end + 1, h[end, col]),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="right",
                    va="bottom",
                    fontsize=8,
                    color=INK2,
                )
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(axis="both", colors=MUTED, labelsize=8, length=0)
        ax.set_xlim(0.5, epochs + 0.5)
        ax.xaxis.set_major_locator(FixedLocator(list(range(step, epochs + 1, step))))
        if k // cols == (len(runs) - 1 - k % cols) // cols:  # the lowest panel of its column
            ax.set_xlabel("epoch", fontsize=8.5, color=MUTED)
            ax.tick_params(axis="x", labelbottom=True)
    ax = axes.flat[0]
    if log_scale:
        ax.set_yscale("log")
        ticks = [t for e in range(-6, 7) for t in (10.0**e, 2 * 10.0**e, 5 * 10.0**e) if low / 1.3 <= t <= high * 1.3]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
        ax.set_ylim(low / 1.25, high * 1.25)
    else:
        ax.set_ylim(0.0, high * 1.08)
    fig.suptitle(title, x=0.012, y=0.992, ha="left", va="top", fontsize=13, fontweight="semibold", color=INK)
    fig.text(
        0.012,
        0.992 - 0.36 / fig.get_figheight(),
        note + " One panel per head, all on one %sscale." % ("logarithmic " if log_scale else ""),
        ha="left",
        va="top",
        fontsize=9,
        color=INK2,
    )
    keys = [
        Line2D([], [], color=TRAINED, lw=1.7),
        Line2D([], [], color=HELD, lw=1.7),
        Line2D([], [], color=HELD, lw=0, marker="o", ms=7.5, mfc=HELD, mec=SURFACE, mew=1.6),
    ]
    fig.legend(
        keys,
        ["views trained on", "places held back from training", "the epoch kept: lowest loss on the places held back"],
        loc="upper left",
        bbox_to_anchor=(0.006, 0.992 - 0.56 / fig.get_figheight()),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        labelcolor=INK2,
        handlelength=1.8,
        columnspacing=1.8,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - 0.78 / fig.get_figheight()), h_pad=1.6, w_pad=1.4)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=T.DATA, help="the folder that holds camhead/ and occlusion/")
    a = ap.parse_args(argv)
    done = []
    for folder, file, title, note in SOURCES:
        path = os.path.join(a.data, folder, file)
        if not os.path.isfile(path):
            print("no %s: nothing was trained there yet" % path)
            continue
        done.append(of_run(path, title, note))
    return done


if __name__ == "__main__":
    main()
