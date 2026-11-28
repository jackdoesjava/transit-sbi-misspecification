# Reading list

Ordered so each group can be read before the code that uses it. (*) marks the ones to know
well enough to answer questions on.

## Transits and TESS noise
- (*) Pont, Zucker & Queloz 2006, "The effect of red noise on planetary transit detection"
- (*) Winn et al. 2008 (arXiv 0804.4475, XO-3b): the time-averaging beta factor and the
  "rosary bead" method. Our null folds are a descendant of both
- Carter & Winn 2009, wavelet likelihood for correlated noise
- Mandel & Agol 2002; Agol, Luger & Foreman-Mackey 2020: the transit model
- (*) Kipping 2013, "Efficient, uninformative sampling of limb darkening coefficients"
- Foreman-Mackey et al. 2017, "Fast and scalable Gaussian process modeling" (celerite)
- Davenport et al. 2014: the flare template
- Jenkins et al. 2016 (SPOC); Smith et al. 2012 and Stumpe et al. 2012 (PDC)

## Simulation-based inference
- (*) Cranmer, Brehmer & Louppe 2020, "The frontier of simulation-based inference"
- (*) Papamakarios et al. 2021, "Normalizing flows for probabilistic modeling and inference"
- Durkan et al. 2019, "Neural spline flows"
- Greenberg et al. 2019 (NPE-C); Papamakarios et al. 2019 (NLE); Hermans et al. 2020 (NRE)
- Dax et al. 2023, "Neural importance sampling for rapid and reliable gravitational-wave
  inference": reweighting a neural posterior with a real likelihood

## Calibration
- (*) Talts et al. 2018, "Validating Bayesian inference algorithms with SBC"
- (*) Hermans et al. 2022 (arXiv 2110.06581), "A trust crisis in simulation-based inference?
  Your posterior approximations can be unfaithful"
- (*) Lemos et al. 2023, TARP

## Misspecification in SBI
- (*) Cannon, Ward & Schmon 2022, "Investigating the impact of model misspecification in
  neural simulation-based inference"
- (*) Ward et al. 2022, "Robust neural posterior estimation and statistical model criticism"
- Schmitt et al. 2023, "Detecting model misspecification in amortized Bayesian inference"
- Huang et al. 2023, "Learning robust statistics for SBI under model misspecification"
- Wehenkel et al. 2024, RoPE: "Addressing misspecification in SBI through data-driven
  calibration" (arXiv 2405.08719)
- (*) O'Callaghan, Mandel & Gilmore, "Robust amortized SBI via learned error models"
  (arXiv 2509.05724). Cambridge Institute of Astronomy, the closest neighbour in astronomy
- (*) Bharti, Dellaporta, Hikida & Briol 2026, "Amortised and provably-robust SBI"
  (arXiv 2602.11325)
- Khoo et al. 2026, "Minimum distance summaries for robust NPE" (arXiv 2602.09161)

## Generalised Bayes
- (*) Bissiri, Holmes & Walker 2016, "A general framework for updating belief distributions"
- (*) Grunwald 2012, "The safe Bayesian"; Syring & Martin 2019, "Calibrating general
  posterior credible regions": how to pick the learning rate
- Cherief-Abdellatif & Alquier 2020, "MMD-Bayes"
- (*) Dellaporta, Knoblauch, Damoulas & Briol 2022, "Robust Bayesian inference for
  simulator-based models via the MMD posterior bootstrap"
- Knoblauch, Jewson & Damoulas 2022, "An optimization-centric view on Bayes' rule"
- Gao, Deistler & Macke 2023, "Generalized Bayesian inference for scientific simulators via
  amortized cost estimation"
- Kleijn & van der Vaart 2012: what a misspecified posterior converges to (sandwich variance)

## Population
- Hogg, Myers & Bovy 2010; Foreman-Mackey, Hogg & Morton 2014: hierarchical inference by
  reweighting posterior samples
- Fulton et al. 2017; Van Eylen et al. 2018; Ho & Van Eylen 2023: the radius valley
- Loredo 2004: selection effects
