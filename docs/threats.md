# Threats to validity

A running list. Each entry says what could be wrong, what has been done about it, and
what is still open. Nothing is removed; entries get closed.

## Leakage and splits

1. Same star on both sides. The noise bank is split by a hash of the TIC number, so a star
   is in train or test forever, across sectors. Closed by construction.
2. Same light curve reused many times in a test set. Rows that share a star are not
   independent, so intervals resample stars, not rows. With few test stars the intervals
   are wide and should be reported that way.
3. Nearby stars share instrument systematics (same camera, CCD, sector). Splitting by TIC
   does not separate them, so "real noise" scores may be a little optimistic. Open: repeat
   with a split by sector or by camera/CCD.
4. Known planets and TOIs are kept out of the noise bank, but undetected planets and
   shallow eclipsing binaries are certainly still in it.

## Injection

5. Injected transits are exactly the simulator's transit model: circular, quadratic limb
   darkening, no dilution, no spot crossings. Results measure noise misspecification only.
6. Injection is after PDC (the SPOC systematics correction), so any distortion PDC causes
   to a real transit is missing. Pixel-level injection would be needed to include it.
7. PDC has already removed some stellar and instrument noise from the quiet stars, and
   "quiet" is a label we chose. Failure rates on quiet stars are a lower bound.
8. The catalogue duration is simulated as truth with 10% lognormal scatter. Real catalogue
   errors have a longer tail and correlate with signal-to-noise.

## Prior and selection

9. Coverage is averaged over our prior, which is not the true population. Always read it
   together with the split by signal-to-noise and impact parameter.
10. The signal-to-noise cut uses the true parameters, not a real detection pipeline. Real
    selection depends on the noise, and that dependence is missing here.
11. Circular orbits are assumed. For real eccentric planets the density is biased (the
    photo-eccentric effect), and that is misspecification of the transit, not the noise.

## The grid

12. Cell values depend on the amplitude ranges of each noise model. "Flares hurt more than
    red noise" is a statement about those ranges. The real-noise columns are the ones that
    are not our choice.
13. A network trained on a mixture that contains the test noise is not facing
    misspecification. Robustness claims need leave-one-noise-out training.
14. One training seed per cell so far. Differences smaller than the seed-to-seed spread
    mean nothing; repeat with more seeds before ranking methods.
15. A network that fails on white noise when trained on white noise is a training problem,
    not misspecification. Off-diagonal failures are read relative to the diagonal.

## Real planets

16. Published values are not ground truth: other data, other detrending, other priors,
    summary numbers only. Disagreement is not automatically our error.
17. Published TESS values share their photons with ours, so the two errors are correlated
    and z-scores should be narrower than a unit normal even if both are right.

## Population

18. Planet radius is radius ratio times stellar radius, and the stellar radius error (often
    3 to 7%) is comparable to the width of the radius valley. If that dominates, better
    radius ratios cannot sharpen the valley. Needs a power calculation first.
19. TOIs are candidates with false positives and no simple completeness. No occurrence
    claims without a completeness model.
20. Histograms of posterior means are not a population estimate. Use hierarchical
    reweighting of posterior samples by the training prior.

## Software

21. The folded-window input ignores structure outside the window apart from eight null
    folds. A method given the full light curve might do better.
22. Positive outliers (flares) are not clipped in the main pipeline. Clipping is standard
    practice, so the flare column must be repeated with clipping on.
