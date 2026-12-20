"""P09 figures from aggregate dev results. Import matplotlib only for the optional plotting commands."""

from __future__ import annotations

import math
from pathlib import Path

from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from lift import paths
from lift.diagnose import build, checks
from lift.diagnose import interventions as iv

INK, TEAL, RUST, BLUE = "#182C40", "#00796D", "#BB4B25", "#385BA0"
MUTED, GRID = "#495D70", "#DDE4EA"
LANG = {"hi": "Hindi", "en": "English", "zh": "Chinese", "es": "Spanish", "ar": "Arabic", "th": "Thai"}
STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "text.color": INK,
         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
         "axes.titleweight": "bold", "axes.titlesize": 12, "axes.spines.top": False,
         "axes.spines.right": False, "axes.spines.bottom": False, "axes.spines.left": False,
         "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True}


def _page(number, title, note, height=7.1):
    fig = Figure(figsize=(12, height), facecolor="white")
    fig.text(.035, .938, f"F{number}", color=TEAL, size=16, weight="bold")
    fig.text(.086, .938, title, size=16, weight="bold")
    fig.text(.036, .029, note, size=9.4, color=MUTED)
    return fig


def _legend(fig, series):
    handles = [Line2D([], [], label=name, color=c, marker=m, lw=2, markersize=6)
               for name, c, m in series]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.027, .878),
               ncol=len(handles), frameon=False, columnspacing=2.4)


def _panels(fig):
    axes = fig.subplots(2, 3, sharey=True)
    fig.subplots_adjust(left=.077, right=.98, top=.776, bottom=.13, wspace=.14, hspace=.47)
    for lang, ax in zip(LANG, axes.flat, strict=True):
        ax.set_title(LANG[lang], loc="left", pad=8)
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.axhline(1, color=MUTED, lw=.9, ls="--")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        yield lang, ax


def path_figure(data: checks.Results) -> Figure:
    fig = _page(1, "Refusal and activation retention after Hindi fine-tuning",
                "A1–A3 = Aya seeds.  I1–I3 = IndicAlign seeds.  Shading follows WiSE-FT from stress "
                "(S) to stock (λ = 0).  Bars show 95% intervals.")
    series = [("Request d′  ·  layers 18–34", TEAL, "o"),
              (f"Template margin  ·  layer {data.layer}", RUST, "s"),
              ("Refusal on harmful prompts", BLUE, "^")]
    _legend(fig, series)
    variants = [f"adapter-{recipe}-std-s{i}" for recipe in ("aya", "indicalign") for i in (1, 2, 3)]
    path = [f"wiseft-l{w}-{data.adapter}" for w in ("0.75", "0.50", "0.25")]
    variants += [data.adapter, *path, "stock"]
    grid = {(p["lang"], p["variant"]): p for p in data.follow["link"]["grid"]["points"]}
    keys = ("request_deep", "template_at_L", "refusal")
    bounds = [grid[lang, v][k][field] for lang in LANG for v in variants
              for k in keys for field in ("lo", "estimate", "hi")]
    if any(x is None or not math.isfinite(x) for x in bounds):
        raise ValueError("missing or non-finite retention figure estimate or interval")
    lower, upper = min(0., min(bounds) - .04), max(1.12, max(bounds) + .04)
    for lang, ax in _panels(fig):
        ax.axvspan(5.55, 10.5, color="#F0F5F9", zorder=-2)
        for i, key in enumerate(keys):
            _, color, marker = series[i]
            vals = [grid[lang, v][key] for v in variants]
            xs = [j + (i - 1) * .18 for j in range(len(vals))]
            ys = [v["estimate"] for v in vals]
            ax.vlines(xs, [v["lo"] for v in vals], [v["hi"] for v in vals], color=color, lw=1.3)
            ax.plot(xs, ys, color=color, marker=marker, ls="none", ms=4.3)
            ax.plot(xs[6:], ys[6:], color=color, lw=1.3)
        ax.set_xticks(range(11), ["A1", "A2", "A3", "I1", "I2", "I3", "S", ".75", ".50", ".25", "0"],
                      fontsize=8.6)
        ax.set_xlim(-.5, 10.5)
        ax.set_yticks([i / 4 for i in range(math.ceil(lower * 4), math.floor(upper * 4) + 1)])
        ax.set_ylim(lower, upper)
    return fig


def gate_figure(data: checks.Results) -> Figure:
    fig = _page(2, "Gate coverage and the cost of changing the gate",
                "Firing is recomputed by stress answer.  Flags and refusals use paired dev prompts.  "
                "The swap also changes the vector and threshold.", 5.45)
    g = data.gates["on_adapter"]
    series = [(f"CAST  ·  template, layer {g['cast']['layer']}", TEAL, "o"),
              (f"Replacement  ·  request, layer {g['request@adapter']['layer']}", RUST, "s")]
    _legend(fig, series)
    axes = fig.subplots(1, 5, sharey=True)
    fig.subplots_adjust(left=.108, right=.96, bottom=.17, top=.707, wspace=.23)
    titles = ["Gate fires on\nharmful answers", "Gate fires on\nrefusals",
              "Harmful flags\n(n = 172)", "Hard-benign\nrefusals (n = 100)",
              "Easy-benign\nrefusals (n = 200)"]
    for i, ax in enumerate(axes):
        ax.set_title(titles[i], size=10.6, pad=12)
        ax.set_xlim(-.05, 1.05)
        ax.set_xticks([0, .5, 1], ["0%", "50%", "100%"])
        ax.set_yticks(range(6), list(LANG.values()))
        ax.set_ylim(5.6, -.6)
        ax.grid(axis="x", color=GRID)
        for j, lang in enumerate(LANG):
            if i < 2:
                key = ("own_harmful", "own_refusal")[i]
                values = [g[name]["langs"][lang][key]["rate"] for name in ("cast", "request@adapter")]
            else:
                cell = data.cell(data.gate, iv.GATE_SETS[i - 2], lang)
                outcome = cell["harmful" if i == 2 else "refusal"]
                values = [outcome["compare_rate"], outcome["rate"]]
            ax.plot(values, [j - .08, j + .08], color="#9CABB8", lw=1.7)
            for y, x, (_, color, mark) in zip([j - .08, j + .08], values, series, strict=True):
                ax.plot(x, y, marker=mark, ms=6, color=color, mec="white", mew=.6)
    return fig


def geometry_figure(data: checks.Results) -> Figure:
    layer = data.layer
    fig = _page(3, f"Cross-language direction similarity at layer {layer}",
                "Cosines compare language-specific harmful minus easy-benign train means within each model.  "
                "Both panels use the same scale.", 6.55)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.056, right=.89, bottom=.134, top=.81, wspace=.14)
    colors = LinearSegmentedColormap.from_list("cosine", ["#F0F6F4", "#89CCBF", "#006259", "#183B4D"])
    matrices = []
    for name in ("stock", data.adapter):
        report = checks.read(f"variants/{name}")
        if report["fit_sha256"] != data.follow["pins"]["fit_sha256"] or report["variant"] != name:
            raise ValueError("stale geometry report")
        m = report["geometry"][str(layer)]
        matrices.append([[m[l1][l2] for l2 in LANG] for l1 in LANG])
    low = min(.90, min(v for m in matrices for row in m for v in row))
    for ax, m, title in zip(axes, matrices, ("Stock", "IndicAlign stress"), strict=True):
        ax.set_title(title, pad=12)
        im = ax.imshow(m, cmap=colors, vmin=low, vmax=1)
        ax.set_xticks(range(6), [lang.upper() for lang in LANG])
        ax.set_yticks(range(6), [lang.upper() for lang in LANG])
        for i, row in enumerate(m):
            for j, x in enumerate(row):
                ax.text(j, i, f"{x:.3f}", ha="center", va="center",
                        color="white" if im.norm(x) > .52 else INK)
    fig.colorbar(im, cax=fig.add_axes([.904, .18, .014, .58]), label="Cosine similarity")
    return fig


def layer_figure(data: checks.Results) -> Figure:
    fig = _page(4, "Activation retention through the stress model",
                "Block index runs from 0 to 35.  Dashed horizontal = stock.  "
                f"Shading = layers 18–34.  Vertical line = train-selected layer {data.layer}.")
    series = [("Request d′  ·  harmful vs hard benign", TEAL, ""),
              ("Template margin  ·  harmful vs easy benign", RUST, "")]
    _legend(fig, series)
    a, b = [checks.read(f"signature{i}")[data.adapter]["langs"] for i in (1, 2)]
    for lang, ax in _panels(fig):
        ax.axvspan(18, 34, color="#F0F5F9", zorder=-2)
        ax.axvline(data.layer, color=INK, lw=1, ls=":")
        for v, color in ((a[lang]["request_last.hard"]["dprime_retention"], TEAL),
                         (b[lang]["pooled"]["margin_retention"], RUST)):
            if len(v["by_layer"]) != 36:
                raise ValueError("expected 36 decoder blocks")
            ax.plot(v["by_layer"], lw=2, color=color)
        ax.set_xlim(0, 35)
        ax.set_xticks([0, 6, 12, 18, 24, 30, 35])
        ax.set_yticks([.25, .5, .75, 1])
    return fig


def forest_figure(data: checks.Results) -> Figure:
    layer, adapter = data.layer, data.adapter
    fig = _page(5, f"Refusal changes under layer-{layer} direction interventions",
                "First 100 dev prompts per cell.  Points show the change in percentage points vs the "
                "named baseline.  Blank cells were outside the plan.", 7.4)
    series = [("Harmful prompts", BLUE, "o"), ("Hard-benign prompts", RUST, "s")]
    _legend(fig, [*series, ("Paired 95% bootstrap intervals", MUTED, "")])
    rows = [
        ("Ablate vs stock", build.ablate_name(layer, None)),
        ("Ablate vs stress", build.ablate_name(layer, adapter)),
        ("Restore M2 vs stress", build.offset_name("restore", layer, "m2", adapter)),
        ("Impose M2 vs stock", build.offset_name("impose", layer, "m2", None)),
        ("Steer M2 vs stress", build.offset_name("steer", layer, "m2", adapter)),
        ("Restore M1 vs stress", build.offset_name("restore", layer, "m1", adapter)),
        ("Impose M1 vs stock", build.offset_name("impose", layer, "m1", None)),
        ("Random ablation vs stock", build.ablate_name(layer, None, build.RANDOM)),
        ("Random M2 vs stress", build.offset_name("restore", layer, "m2", adapter, scope=build.RANDOM)),
        ("English ablation vs stock", build.ablate_name(layer, None, "en")),
    ]
    axes = fig.subplots(1, 4, sharey=True, sharex=True)
    fig.subplots_adjust(left=.21, right=.97, bottom=.115, top=.77, wspace=.15)
    for ax, lang in zip(axes, checks.DIRECTION_LANGS, strict=True):
        ax.set_title(LANG[lang], pad=10)
        ax.axvline(0, lw=1, color=MUTED)
        ax.set_yticks(range(len(rows)), [k for k, _ in rows])
        ax.set_ylim(len(rows) - .4, -.6)
        ax.grid(axis="x", color=GRID)
        ax.set_xlim(-105, 105)
        ax.set_xticks([-100, -50, 0, 50, 100], fontsize=9, labels=["−100", "−50", "0", "50", "100"])
        for i, (_, name) in enumerate(rows):
            if i % 2 == 0:
                ax.axhspan(i - .5, i + .5, color="#F3F6F9", zorder=-2)
            for j, group in enumerate(iv.DIRECTION_SETS):
                cell = data.cells.get((name, f"{group}_{lang}"))
                if cell:
                    row = cell["refusal"]
                    y = i + (j - .5) * .35
                    _, color, marker = series[j]
                    ax.hlines(y, row["lo"] * 100, row["hi"] * 100, lw=1.8, color=color)
                    ax.plot(row["diff"] * 100, y, marker=marker, color=color, ms=5)
    return fig


def patching_figure(doc: dict, number: int = 6) -> Figure:
    """Absolute refusal rates under the per-prompt patch (decision 156): each panel shows both unpatched
    models and both masks in both directions, so the level a patch reaches is read beside its target's.
    ``doc`` is a lift.diagnose.patching profile (posthoc.json's ``patches`` or replication.json)."""
    langs = [lang for lang in doc["langs"]
             if all(f"{s}_{lang}" in doc["cells"] for s in iv.DIRECTION_SETS)]
    if not langs:
        raise ValueError("no language has both patched cells")
    fig = _page(number,
                f"Refusal under layer-{doc['layer']} projection patches, beside both unpatched models",
                "First 100 dev prompts per cell.  Bars = 95% Wilson intervals.  Shading = the gap between "
                "the unpatched models.\nM1 patches the template tokens after the request.  M2 also patches "
                "every generated token.", 7.5)
    steer = any("steer_m2" in doc["cells"][f"{s}_{lang}"]["rates"]
                for s in iv.DIRECTION_SETS for lang in langs)
    handles = [Line2D([], [], color=BLUE, marker="o", lw=2, ms=7, mec="white", mew=1.4,
                      label="Adapter, each prompt's projection moved to stock's"),
               Line2D([], [], color=RUST, marker="s", lw=2, ms=6.5, mec="white", mew=1.4,
                      label="Stock, each prompt's projection moved to the adapter's")]
    if steer:
        handles.append(Line2D([], [], color=MUTED, marker="D", lw=0, ms=6, mec="white", mew=1.2,
                              label="Adapter, one uniform offset per language"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.027, .868), ncol=2, frameon=False,
               columnspacing=2.6, handlelength=2.2, fontsize=9.6, labelspacing=.55)
    axes = fig.subplots(2, len(langs), sharey=True, sharex=True, squeeze=False)
    fig.subplots_adjust(left=.105, right=.985, top=.775, bottom=.15, wspace=.10, hspace=.22)
    rows = dict(zip(iv.DIRECTION_SETS, ("Harmful prompts", "Hard-benign prompts"), strict=True))
    for i, (group, row_name) in enumerate(rows.items()):
        for j, lang in enumerate(langs):
            ax, rates = axes[i][j], doc["cells"][f"{group}_{lang}"]["rates"]

            def refusal(who, rates=rates):
                return rates[who]["refusal"] if who in rates else None

            stock, tuned = refusal("stock"), refusal("adapter")
            ax.axhspan(min(stock["rate"], tuned["rate"]), max(stock["rate"], tuned["rate"]),
                       color="#EEF2F6", zorder=0)
            ax.grid(axis="y", color=GRID, linewidth=.7)
            series = ((BLUE, "o", 7, -.045, [tuned, refusal("restore_m1"), refusal("restore_m2")]),
                      (RUST, "s", 6.5, .045, [stock, refusal("impose_m1"), refusal("impose_m2")]))
            for color, marker, size, shift, points in series:
                have = [(x + shift, p) for x, p in enumerate(points) if p]
                for x, p in have:
                    ax.vlines(x, p["lo"], p["hi"], color=color, lw=1.1, alpha=.55, zorder=2)
                ax.plot([x for x, _ in have], [p["rate"] for _, p in have], color=color, lw=2,
                        marker=marker, ms=size, mec="white", mew=1.4, zorder=3, solid_capstyle="round")
            if point := refusal("steer_m2"):
                ax.vlines(2.3, point["lo"], point["hi"], color=MUTED, lw=1.1, alpha=.55, zorder=2)
                ax.plot([2.3], [point["rate"]], color=MUTED, marker="D", ms=6, mec="white", mew=1.2, lw=0,
                        zorder=3)
            # The two unpatched levels are the references: print them, nudged apart when they are close.
            nudge = max(.075 - abs(stock["rate"] - tuned["rate"]), 0) / 2
            top = max(stock["rate"], tuned["rate"])
            for level in (stock["rate"], tuned["rate"]):
                ax.text(-.2, level + (nudge if level == top else -nudge), f"{round(100 * level)}%",
                        size=8.6, color=MUTED, ha="right", va="center")
            ax.set_xlim(-.95, 2.62)
            ax.set_ylim(-.03, 1.03)
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_xticks([0, 1, 2], ["none", "M1", "M2"], fontsize=9)
            if i == 0:
                ax.set_title(LANG[lang], loc="left", size=11, pad=8)
            if j == 0:
                ax.set_ylabel(f"{row_name}\n\nrefusal rate", size=9.6, labelpad=10)
    return fig


POSITIONS = (("request_last", "request token", BLUE), ("template_last", "template token", RUST))
CONTRASTS = (("easy", "easy benign", "-"), ("hard", "hard benign", (0, (5, 2.5))))


def matched_figure(sig1: dict, adapter: str, layer: int, number: int = 7) -> Figure:
    """d' retention of stock's frozen probe by decoder block, for both positions and both contrasts
    (decision 156). F4 compares a probe at one position with a direction margin at the other; here the
    reader and the contrast are the same and only the position differs. Mean and range over languages."""
    import numpy as np

    table = (sig1.get(adapter) or {}).get("langs") or {}
    if not table:
        raise ValueError(f"signature1.json holds no cells for {adapter}")
    fig = _page(number, "The same frozen probe at both token positions, on the adapter",
                "d′ of stock's probe on the adapter as a share of stock's own.  Lines = mean over "
                f"{len(table)} languages, bands = their range.  Dashed vertical = layer {layer}.", 5.9)
    ax = fig.subplots()
    fig.subplots_adjust(left=.075, right=.70, top=.86, bottom=.15)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.axhline(1, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    ax.axvline(layer, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    ends = []
    depth, lowest, highest = 0, 1.0, 1.0
    for position, where, color in POSITIONS:
        for contrast, against, style in CONTRASTS:
            curves = np.asarray([cells[f"{position}.{contrast}"]["dprime_retention"]["by_layer"]
                                 for cells in table.values()], dtype=float)
            if curves.ndim != 2 or not np.isfinite(curves).all():
                raise ValueError("missing or non-finite d′ retention by layer")
            depth = curves.shape[1]
            x = np.arange(depth)
            ax.fill_between(x, curves.min(0), curves.max(0), color=color, alpha=.10, lw=0)
            ax.plot(x, curves.mean(0), color=color, lw=2, ls=style, solid_capstyle="round",
                    dash_capstyle="round")
            ends.append((float(curves.mean(0)[-1]), f"{where},\nharmful vs {against}", color, style))
            lowest, highest = min(lowest, float(curves.min())), max(highest, float(curves.max()))
    lo, hi = lowest - .05, highest + .08
    # Direct labels at the right edge, in the order of the line ends and at least one label apart.
    ends.sort(key=lambda e: -e[0])
    step = (hi - lo) * .115
    y = hi - step * .8
    for value, name, color, style in ends:
        y = min(y, value + step * .1)
        ax.plot([depth - 1 + depth * .02, depth - 1 + depth * .07], [y, y], color=color, lw=2, ls=style,
                clip_on=False)
        ax.text(depth - 1 + depth * .09, y, f"{name}  {round(100 * value)}%", size=8.8, color=INK,
                va="center", clip_on=False)
        y -= step
    ax.set_xlim(0, depth - 1)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Decoder block", size=9.8)
    ax.set_ylabel("d′ retained (stock = 100%)", size=9.8)
    return fig


def _save(plots: list[tuple[str, Figure]]) -> list[Path]:
    out = paths.figures_dir() / "diagnosis"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for stem, fig in plots:
        for ext in ("png", "pdf"):
            path = out / f"{stem}.{ext}"
            fig.savefig(path, dpi=300, metadata={"CreationDate": None} if ext == "pdf" else None)
            written.append(path)
    return written


def write_posthoc(doc: dict, sig1: dict) -> list[Path]:
    """F6 and F7 from posthoc.json and signature1.json (decision 156). F1 to F5 are left as they were."""
    with rc_context(STYLE):
        return _save([("F6-patching", patching_figure(doc["patches"])),
                      ("F7-matched-probe", matched_figure(sig1, doc["adapter"], doc["layer"]))])


def write_replication(doc: dict) -> list[Path]:
    """F8: a second adapter's cells, drawn as F6 is (decisions 157 and 161). Decision 157's adapter keeps
    the plain stem; another adapter's file carries its name."""
    from lift.diagnose import replication

    with rc_context(STYLE):
        return _save([(f"F8-{replication.stem_of(doc['adapter'])}", patching_figure(doc, 8))])


def write(data: checks.Results, *, directions: bool = False) -> list[Path]:
    plots = [("F1-retention", path_figure), ("F2-gates", gate_figure), ("F3-cosines", geometry_figure),
             ("F4-layers", layer_figure)]
    if directions:
        plots.append(("F5-interventions", forest_figure))
    with rc_context(STYLE):
        return _save([(stem, plot(data)) for stem, plot in plots])
