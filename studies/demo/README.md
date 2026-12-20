# The demo page: its model and data

A static page (`demo/` at the repository's root) puts S0-thin on sliders: a section, its angle of
attack and its Reynolds number in; lift and drag out, each with its spread, and their ratio L/D,
beside the trust gate's flag and the nearest verified CFD case. This folder holds the script that
writes the page's data; the model the page runs is `demo/model.js`. The page itself, its section
drawing and its pressure panel come later (the project's week 7).

## What the page runs, and what it does not answer

The page runs one model live: S0-thin, the camber study's (`studies/camber/README.md`). It is S0's
recipe (`prereg.md`, "The surrogates") on other inputs: in place of a 4-digit section's maximum
camber and its position, the zero-lift angle and the quarter-chord moment of its mean line in
thin-airfoil theory (`foam_surrogate.thin_airfoil`), then the thickness, the angle of attack and
log10 of the Reynolds number. So it takes a 4-digit section and a NACA 5-digit simple mean line
alike. Its one pre-registered result is the camber study's: no, in lift and in drag, by that
study's rule. Its predictions of the dataset's judged sets were made after that answer
(`studies/camber/judged.csv`; `prereg.md`, "20 December 2026: S0-thin's predictions of the judged
sets, after the fact"), so they answer nothing.

The page answers nothing new. Every number it shows comes from a committed file; it predicts with
S0-thin as committed, fitted to the 500 training cases and gated as the camber study gated it; and
no file under `studies/surrogates/` or `studies/camber/` changes for it. Neither S0 nor S1 is on
the page.

## Files

- `export.py` (`make demo`) writes, from committed files only, `demo/data/s0-thin.json`: S0-thin's
  three kernels (scikit-learn's log-scaled hyperparameters, from `studies/camber/fits/`), the
  scaling of its inputs, its gate's thresholds, the 500 training cases it was fitted to, each with
  its design and its fine Cl, Cd and Cm, and how many cases its band S ± 1.96σ held the fine value
  on (on each judged set, after the fact, and on the camber study's lines, as that study reports it
  beside its answer); and `demo/data/cases.json`: every verified case, the dataset's 790, question
  4's 12 re-run candidates and the camber study's 32, each with its design, its fine values, φ_ext
  and U_num, foam-verify's verdicts and the stop rule's, and whether the stop rule flagged it, and
  why. It reads every source from one commit, the one HEAD names when it starts (it prints it), so
  it runs in a git checkout and an edit not yet committed does not reach the page; it refuses a fit
  or a gate whose SHA-256 is not the one the fit's record names, and a manifest whose cases are not
  the ones it was solved from, in order. Each file names its sources with their SHA-256.
- `demo/model.js`, an ES module with no dependency: the thin-airfoil numbers of a design's mean
  line (a port of `thin_airfoil`), S0-thin rebuilt from `s0-thin.json`, its distance d to the
  training cases, the gate's score and flag, and L/D. `demo/package.json` tells Node, which the
  tests run, that the folder's `.js` files are ES modules.
- `tests/test_demo_model.py`, with `tests/demo_model.mjs`, runs `model.js` under Node at every case
  with a committed prediction of S0-thin and holds its Cl, Cd and Cm, their spreads, d and L/D to
  those predictions. It is skipped where `node` is not found.

## Why float64, and how close

S0-thin cannot run in float32, the precision of most browser machine-learning runtimes. Its
noise terms are 1.5e-6 to 4.9e-5 of its labels' variance and its kernels' variance about a
thousand times theirs, so its kernel matrices' condition numbers are 1e10 to 3e11, more than a
thousand times float32's 1/ε of 8.4e6: in float32, numpy's Cholesky factorisation refuses all
three as not positive definite. Its weights reach about 6,000, and they cancel in sums of up to
about 1e8 of the labels' standard deviations where the predictions are a few: with the factor,
the weights and the kernel vector k worked out in float64 and cast, and only the prediction's
products and sums in float32 (the mean as k·α, the variance through the factor's inverse), at the
322 cases below the mean moved by up to 1.81 in lift and the spread came out zero at every one. A
JavaScript number is a double, as numpy's float64 is, so `model.js` builds the kernel matrix, its
Cholesky factor and the weights when the page loads, as scikit-learn does when the fit is rebuilt
(three kernels on 500 cases, about 70 ms on the development machine), and predicts as scikit-learn
predicts (about 0.3 ms).

At every case with a committed prediction of S0-thin (322: its 50 validation cases, the 240 judged
cases and the camber study's 32) `model.js` agrees with those predictions to about 1e-8 in lift
and better in drag and moment, with the spreads to 3e-7 of themselves. The same posterior worked
out in numpy, with numpy's own Cholesky factor and solves, differs from them by about as much
(1.3e-8 in lift's mean), as does one whose factor is worked out row by row in Python, while
scikit-learn's own route, run again, gives them to the bit. The test's tolerances, and the
agreement they were set from, are in `tests/test_demo_model.py`. Away from those cases, at 468
designs over the box the page's sliders are to span (m 0 to 8%, p 0.2 to 0.6, t 8% to 24%, α −4°
to 14°, Re 2 to 6 million; symmetric sections among them) and on each 5-digit line, `model.js`
agrees with scikit-learn's route to 3.6e-8 in lift's mean, 9.3e-11 in drag's and 3.4e-8 in
moment's, with the spreads to 3e-7 of themselves and the same flag at every one: the moment's
difference there is above the test's tolerance, set at the 322 cases, and some 2,000 times below
the smallest spread among those designs.

`model.js` works out each design's inputs itself, the 500 training cases' included, so the export
writes no number it has worked out but the counts of cases inside the band: it re-serialises
committed values, read from the commit, and so writes the same bytes from the same commit on any
machine. (numpy's float64 cosine, which `thin_airfoil` uses, has a code path for AVX-512
processors, so inputs worked out in Python could differ in their last bits from one machine to
another.)
