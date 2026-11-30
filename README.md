# transit-sbi-misspecification

Work in progress. When does neural simulation-based inference become overconfident about
exoplanet transits, because real stars are noisier than the simulator thinks?

First result: a neural posterior trained on white noise is well calibrated on quiet TESS stars,
but on active stars its 95% intervals for the planet-to-star radius ratio contain the truth only
80% of the time.

![coverage](docs/coverage.png)

## What has been done

- 1,650 TESS 2-minute light curves downloaded and cleaned: 150 known-planet hosts and 1,500
  random stars, plus 4 from a smoke test. The noise stars are split by TIC number, so none is
  in both train and test (296 quiet and 193 active test stars).
- A full-sector JAX simulator. The transit model agrees with batman to 1e-6. Simulated and real
  light curves go through the same detrending, folding and binning.
- Four synthetic noise models (white, granulation, systematics, flares), and real TESS noise with
  injected transits.
- Neural posterior and ratio estimation, an explicit likelihood with NUTS, and calibration checks
  (coverage, SBC, TARP) which are tested on deliberately broken posteriors.

Quiet stars turn out to be close to white at transit timescales: depths measured off-transit
scatter 1.05 times the white-noise expectation (median). For active stars it is 1.95.

## Results so far

Coverage of the 95% interval for radius ratio, both networks trained on white noise only.
2,048 injected transits per column. Brackets are bootstrap intervals over stars.

| tested on | CNN summaries | hand-made summaries |
|---|---|---|
| white | 94.8 (93.7 to 95.9) | 93.8 (92.9 to 94.9) |
| real, quiet | 94.0 (93.1 to 95.0) | 93.4 (92.3 to 94.3) |
| real, active | 80.4 (77.6 to 82.8) | 78.9 (76.5 to 81.1) |
| granulation | 85.1 (83.5 to 86.6) | 85.1 (83.4 to 86.6) |
| systematics | 86.6 (84.9 to 87.9) | 84.9 (83.6 to 86.4) |
| flares | 87.7 (86.4 to 89.1) | 87.8 (86.6 to 89.3) |

For the CNN the failure is mostly overconfidence: average bias is below 0.004 dex in every column.
A few active-star cases are extreme outliers and still need looking at.

Checked against importance weights with the exact white-noise likelihood, the CNN posterior for
log radius ratio is about 12% too wide (median), shifted by about 0.2 posterior sd. The weights are
unreliable for a few stars (5th percentile effective sample size 39 of 2,048), so this is not a
clean confirmation yet.

## Limits

- One training seed per network. Small differences between columns mean nothing yet.
- The planets are synthetic, injected after the TESS pipeline.
- Flares are not clipped, which is normal practice and would probably help.
- Synthetic noise amplitudes are my choice; the real-noise rows are not.
- Timings are from a CPU simulator (about 450 to 1,050 full sectors per second).

More in [docs/threats.md](docs/threats.md). Papers are in [docs/reading.md](docs/reading.md).

## Still to do

1. Finish the train-noise x test-noise grid (2 of 22 networks done) and repeat with more seeds.
2. Finish the NUTS comparison, add flare clipping, put ratio estimation in the grid.
3. Run the robust methods: mixed-noise training with one model left out, tempered posteriors with
   a learning rate measured off-transit, conformal widening. The code exists, results do not.
4. Trust score: the scores are written and unit tested, the evaluation is not.
5. Compare with published parameters of known planets (script written, not run).
6. Work out whether a radius-valley study is feasible given stellar radius errors.
7. Run CI and the Docker build, and write the paper.

## Running it

```
pip install -e .[dev,mcmc]
pytest
python scripts/get_stars.py planets && python scripts/get_stars.py random
python -c "from exosbi.data import bank; bank.build_manifest()"
python -m exosbi.experiments.grid configs/grid.yaml
python -m exosbi.experiments.report configs/grid.yaml
```

Data and checkpoints go to `EXOSBI_HOME` (default `~/.exosbi`). A CUDA build of torch is strongly
recommended. `python scripts/readme_figure.py` redraws the figure.
