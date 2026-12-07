# SYDE 671 Assignment 5 — Optical flow

Moksh Trehan · December 6, 2026

Single-scale Lucas–Kanade and Horn–Schunck optical flow on the supplied synthetic texture, rotating sphere, and Oxford corridor pairs. The report includes the six requested LK quivers, the required Horn–Schunck coefficient λ = 150, controlled window and λ sweeps, measured image residuals, a conditional comparison with the sphere archive's PCM reference, and independent known-motion tests.

## Reproduce

Run from this directory using Python 3.13 (the recorded environment):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/run_validation.py
python run_experiments.py
python build_report.py
```

The experiment script computes all flows and saves full-precision JSON/CSV, NumPy arrays, and actual scientific figures. The report builder reads these measured results. Open `site/index.html` directly or run `python -m http.server 8765 --directory site` and visit `http://127.0.0.1:8765/`. Figures enlarge on click; their direct links work without JavaScript.

To rebuild the PDF and distributable archives:

```sh
python -m pip install -r requirements-report.txt
python export_pdf.py
python package_submission.py
```

The PDF contains the report's full substantive content. `output/syde671-assignment5-submission.zip` contains an offline webpage with PDF and code/data downloads. `output/syde671-assignment5-code.zip` is the runnable project. A rebuilt HTML page's download links become available after export and packaging.

## Implementation

`optical_flow.py` implements both methods from their normal equations, using NumPy/SciPy for array operations and generic linear algebra; no optical-flow library is used. `optical_flow(I1, I2, windowSize, threshold=0.01)` returns `(u, v)`, matching the requested interface. `windowSize` is `(width, height)`. The richer `lucas_kanade` result also contains the accepted mask, smallest eigenvalue, and condition number. Rejected samples are NaN, not zero velocity.

Arrays are indexed `[y, x]`. Forward flow is positive rightward for `u` and downward for `v`, in pixels per frame. Images use their original resolution and declared PNM maximum (255 for synth/sphere; 65,535 for corridor). RGB sphere values become grayscale using weights 0.299, 0.587, 0.114. No contrast stretching, gamma conversion, pyramids, input smoothing, or iterative image warping is performed.

Spatial derivatives are central differences of `(I1 + I2) / 2`, with second-order one-sided differences at the outermost boundary. `It = I2 - I1`. LK uses unnormalized window sums, accepts the smallest structure-tensor eigenvalue at least 0.01, and requires a full window. All requested windows plus 5, 9, 15, 21, and 31 pixels are evaluated for each scene.

Horn–Schunck minimizes exactly the handout's discrete energy: sum of squared brightness-constraint residuals plus λ times the sum of squared horizontal and vertical neighboring-flow differences. λ is **not squared**. The domain includes only existing image-neighbor edges, which gives natural boundaries; velocities are not forced to zero at the image edge. The custom matrix-free operator is solved by preconditioned conjugate gradient to relative residual 1e-8, with a 5,000-iteration cap. The DCT preconditioner changes convergence only, not the energy. Solver history and final residual are saved for every run. This is a linear-system solver, not a multi-scale or repeatedly relinearized optical-flow method.

## Diagnostics and interpretation

Warp diagnostics sample `I2(y + v, x + u)` with bilinear interpolation, with out-of-image samples excluded. Each run's before/after comparison uses identical pixel support. Primary cross-method comparisons use the intersection of the two required LK windows and all five HS runs. Window sweeps use the intersection of all ten runs; λ sweeps use the five HS runs alone. Each domain stays fixed within its comparison; mask counts and selection bias are reported. Coverage and own-support measurements are reported separately. Image residuals are evidence of brightness agreement, **not** independent motion accuracy. Flat regions, repeated texture, interpolation, lighting changes, and occlusions can all affect them.

The sphere PCM reference is included as a supplementary, qualified check. Its binary interpretation and direction are sanity-checked, but complete original capture metadata are unavailable. Reference errors and image residuals are labeled separately. No reference flow is used to estimate the reported flows. No authoritative reference flow is assumed for synth or corridor.

## Files and provenance

- `optical_flow.py`: grayscale input, gradients, LK, HS, and bilinear warp.
- `run_experiments.py`: experiment grid, metrics, figures, and saved arrays.
- `tests/`: independent algorithm and numerical checks.
- `results/`: full-precision measurements, solver histories, and flow arrays.
- `site/`: static HTML, CSS, JavaScript, and generated figures.
- `build_report.py`, `export_pdf.py`, `package_submission.py`: report and release generation.

The package includes only the first two requested images from each course archive and the sphere PCM reference used in the supplementary comparison. The course handout, unused sequence frames, macOS resource forks, temporary review files, and local environments are excluded. The inputs were supplied by the course; their hashes are recorded with the results. Earlier assignment directories and repositories are not part of this project.

## Sources

- Supplied SYDE 671 Assignment 5 handout (adapted from UCSD CS252A); retained locally, excluded from redistribution.
- Lucas and Kanade (1981), *An Iterative Image Registration Technique with an Application to Stereo Vision*: https://idl.uw.edu/living-papers-paper/lucas-kanade/ . This assignment uses a single linearized local solve.
- Horn and Schunck (1981), *Determining Optical Flow*: https://www.sci.utah.edu/~gerig/CS6320-S2013/Materials/Horn-Schunck-1981-orig-article.pdf . The implemented discretization follows the supplied assignment's explicit energy.
