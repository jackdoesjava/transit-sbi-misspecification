"""Coverage curves for the white-trained CNN on three kinds of test noise."""

import matplotlib.pyplot as plt
import numpy as np

from exosbi.diagnostics.calibration import bootstrap_mean
from exosbi.experiments import report
from exosbi.plotting import style

style.use()
df = report.load("grid")
df = df[(df.train == "white") & (df.net == "cnn")]
levels = np.linspace(0.02, 0.99, 50)
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0, 1], [0, 1], ":", color=style.INK2, lw=1)
tests = [("white", "white noise"), ("real_active", "real, active"), ("real_quiet", "real, quiet")]
for (test, label), col in zip(tests, style.SERIES, strict=True):
    g = df[df.test == test]
    hit = (np.abs(g.rank_log10k.to_numpy() - 0.5)[:, None] * 2 <= levels).astype(float)
    lo, hi = bootstrap_mean(hit, g.tic.to_numpy(), 300)
    ax.fill_between(levels, lo, hi, color=col, alpha=0.15, lw=0)
    ax.plot(levels, hit.mean(0), color=col, label=label)
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="nominal coverage", ylabel="actual coverage")
ax.set_title("Radius ratio, trained on white noise")
ax.legend(loc="lower right")
style.save(fig, "docs/coverage.png")
