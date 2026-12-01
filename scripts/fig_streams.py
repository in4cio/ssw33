"""Figure: PractRand detection length for interleaved streams 33*2^(32m) apart.
Reads PractRand logs; a run with a FAIL line ends at its failure length, otherwise it passed to its last length."""
import re, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
def parse(path):
    if not os.path.exists(path): return None
    t = open(path, errors="ignore").read()
    L = re.findall(r"length= ([\d.]+) (\w+)", t)
    if not L: return None
    v, u = L[-1]; gb = float(v) * {"kilobytes": 2**-20, "megabytes": 2**-10, "gigabytes": 1, "terabytes": 1024, "gigabyte": 1, "megabyte": 2**-10}.get(u, 1)
    return gb, ("FAIL" in t)
ms = [31, 28, 24, 20, 19, 18, 17, 16, 12, 8, 4, 1, -1]
var_c = {m: parse(f"{ROOT}/logs/variants/no_corrections_streams/m{'16L' if m == 16 else m}.txt") for m in ms}
ssw = {m: parse(f"{ROOT}/logs/ssw33/istream_m{m}.txt") for m in ms}

BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#1f1f1f", "#d9d9d9"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, ax = plt.subplots(figsize=(5.2, 2.7))
x = range(len(ms)); wbar = 0.38
for k, (data, col, hatch, lab) in enumerate([(var_c, BLUE, None, "variant without the two corrections"), (ssw, ORANGE, "////", "SSW33")]):
    for i, m in enumerate(ms):
        r = data.get(m)
        if r is None: continue
        gb, failed = r; xi = i + (k - 0.5) * wbar
        ax.bar(xi, gb, width=wbar - 0.04, color=col, hatch=hatch, edgecolor="white", linewidth=0.8, label=lab if i == next(j for j, mm in enumerate(ms) if data.get(mm)) else None)
        if not failed:
            ax.text(xi, gb * 1.25, "pass", ha="center", va="bottom", fontsize=6.5, color=INK, rotation=90)
ax.set_yscale("log", base=2)
ax.set_yticks([2**-2, 2**0, 2**2, 2**4, 2**6, 2**8]); ax.set_yticklabels(["0.25", "1", "4", "16", "64", "256"])
ax.set_ylim(2**-3, 2**9)
ax.set_xticks(list(x)); ax.set_xticklabels([str(m) if m >= 0 else "rand." for m in ms])
ax.set_xlabel("shared low words $m$ (streams $33\\cdot 2^{32m}$ outputs apart)")
ax.set_ylabel("output length (GB)")
ax.yaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig("streams.pdf"); fig.savefig("streams.png", dpi=150)
print({m: var_c[m] for m in ms}); print({m: ssw[m] for m in ms})
