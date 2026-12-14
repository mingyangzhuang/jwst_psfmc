# M11 continuous Sérsic n — experimental validation

Base aeff854. The candidate changes the inference guard for free n only, including
aliases, to require prior support within [0.3,7]. Positive fixed n is unchanged.
The lower stress interval [0.2,0.3) is renderer-only. The range check alone
does not guarantee numerical accuracy. Do not infer high-S/N readiness.

## Reproduction

From a checkout with test dependencies and both backends installed, run

```sh
python -m pytest tests/test_free_n.py tests/test_model_inference.py tests/test_joint.py tests/test_rendering.py tests/test_sersic.py
python -m scripts.validate_m11_free_n
python -m scripts.m11_summary
python -m scripts.m11_recovery
python -m scripts.m11_point
python -m scripts.m11_refine
python -m scripts.m11_empirical /path/to/F200W_PSF_OBS_002_4_c.fits
```

Audit scripts report diagnostics even when budgets are exceeded. Inspect results
separately from pytest. Each scan uses 5×6 pixels, source oversampling 16 and
Gaussian response table spacing 1/16 px. The independent reference integrates
the analytic pixel response in source polar coordinates. The error arrays have
axes case, PSF (pre-pixel then effective), metric (whitened norm at unit flux
and pixel sigma 0.02, max pixel, absolute stamp sum, whitened norm at S/N 300).
S/N means the L2 norm of the reference stamp divided by uniform pixel sigma.

|Stage|n|Sobol + edge cases|max whitened norm pre / effective|scan step|scan points|
|---|---|---:|---|---|---:|
|1|0.5–4|512 + 20|0.02008 / 0.02553|0.005|701|
|2|0.2–7|512 + 52|0.02152 / 0.02636|0.005|1361|

Both stages pass the M4 0.1 budget at sigma 0.02, maximum pixel 0.0005
and stamp sum 0.0002. Stage 2 includes 548 cases inside the inference range.
Of those, 0/0, 59/130 and 530/521 exceed 0.1 at S/N 30, 100, 300 respectively.
For the fixed geometry scan (Re 0.7, q 0.52, PA 35, offset 0.19,-0.22),
maximum relative log likelihood errors within 5 log units of the reference
peak are 0.075/0.065, 0.238/0.202 and 0.707/0.590 respectively. Peak n
shifts reach 0.020/0.015. See summary.log for the inference interval and
stages.log for the stress interval. Finite scans cannot exclude narrower features.

Conditional recovery uses 100 noise draws per truth, PSF and S/N with a
uniform grid prior and known flux and geometry. Stage 2 uses 9 interior truths.
Across its eight groups, central 68% coverage spans 62.3–71.7% and 95%
coverage spans 94.2–96.2%. These are pooled diagnostics, not calibration
of an eight-dimensional fit. recovery.log gives stage, PSF, S/N, count,
median standardized residual and coverage. point.log gives PSF, true width
factor, n (0 for PSF only), input point flux, fitted n, host flux and point
flux residual. With unit host and unit point flux, the largest absolute point
bias rose from 0.0061 to 0.098 for a 2% wider injected PSF at fixed geometry.

refine.log gives n, Re, PSF and S/N 300 errors for source/table resolutions
8/16, 16/16, 16/32, 32/32, 32/64. The finest still exceeds 0.1 for
n=0.3, Re=0.03. empirical.log gives n, Re and F200W OBS002 30 mas
differences at 4 and 8 versus 16 source samples per axis at S/N 300.
The 8 versus 16 difference reaches 0.428. This measures resolution sensitivity,
not absolute PSF accuracy. Further work includes convergence for compact sources,
multi-geometry joint posterior coverage, backend agreement with long chains,
and real-data transient tests before production release.

Across separate runs, all 83 existing tests in the four selected modules
and 24 additions passed. regression.log records the initial empty Nautilus
posterior after 400 calls. finaltest.log records the rerun with a 2400 cap
and convergence assertion. emcee is a short smoke test. eight.log records
the extra noiseless independent injection using correlated covariance weights
with nearest-neighbor correlation 0.12. ML recovered n=1.35190 (1.35),
Re=1.31921 (1.32) and flux=1.09991 (1.1).

## High-S/N follow-up

Run the refinement and empirical commands above with an additional
`--fine` flag. These small-stamp audits raise the grid size limit and
require more memory. The production defaults are unchanged.

At S/N 300, a Gaussian response sampled directly at 1/64 pixel with 64
source subcells per axis per pixel gave a maximum error of 0.02065 across
12 checks (n = 0.3, 0.5, 7 and Re = 0.03, 0.7, both PSF conventions).
Interpolating an existing empirical PSF cannot supply those additional
independent response samples.

For the archived F200W ePSF at its native table spacing of 0.25 pixel,
the 16 versus 32 source-grid difference exceeded 0.1 in four of six checks
(n = 0.3, 4, 7 and Re = 0.03, 0.7). The largest difference was 0.11846.
This is a convergence diagnostic only. Increasing the default oversampling
alone would increase runtime without establishing a universal accuracy bound.
