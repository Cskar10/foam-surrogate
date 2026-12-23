# The demo page

A static page (`demo/` at the repository's root) puts S0-thin on sliders, and on a drawing of the
section that a reader can drag: a section, its angle of attack and its Reynolds number in; lift and
drag out, at that angle and over the slider's whole range, each with its spread, and their ratio
L/D, beside the trust gate's verdict, the nearest verified CFD case, and S2's pressure around the
section against the CFD's at the nearest case that has it. This folder holds the scripts that write
the page's data; the page is `demo/index.html`, and the model it runs `demo/model.js`. It is at
<https://cskar10.github.io/foam-surrogate/>: CI (`.github/workflows/ci.yml`) publishes `demo/`, as
the commit holds it, from each push to `main` whose tests pass, unless a newer push overtakes it.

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

The page answers nothing new. Every number it shows comes from the committed files or is worked out
from them, but for what it measures of its own work in the reader's browser: how many predictions
S0-thin has made there, and the time those of the last change took. It predicts with S0-thin as
committed, fitted to the 500 training cases and gated as the camber study gated it; and no file
under `studies/surrogates/` or `studies/camber/` changes for it. Neither S0 nor S1 is on the page.
S2, the ensemble of five Transolvers, does not run in it (a prediction takes 88.3 s of one CPU core,
`studies/surrogates/timing.json`): the page shows the pressure it predicted at the test set's cases
and at question 4's candidates, as those runs kept it.

## The page

From a clean clone:

    make demo                                   # the page's data, from the commit HEAD names
    python3 -m http.server --directory demo 8000

then open <http://localhost:8000>. `make demo` (which needs uv, as the repository's other
commands do) writes the committed `s0-thin.json` and `cases.json` of `demo/data/` again, byte for
byte, so a clone can also serve `demo/` at once; the pressure panel's data come from files a clone
does not have (`pressure.py`, below). The page needs a server because it loads its data with `fetch`
and is an ES module, which browsers refuse to load from a `file://` address. There is no build step
and no dependency.

- **Live, and stored.** S0-thin's prediction, tagged live, is worked out in the page again on every
  change of a control; the nearest verified case and the pressure, tagged stored, were worked out
  beforehand, and the page picks which case to show. On a narrow screen the section to drag comes
  first, over its curves; then the sliders; then the numbers at the design's own angle.
- **The controls.** A 4-digit section's maximum camber m (0 to 8% of the chord), its position p (0.2
  to 0.6) and its thickness t (8% to 24%), or one of the 5-digit simple mean lines, the 210 to the
  250, and its thickness; the angle of attack α (−4° to 14°) and the Reynolds number (2 to 6
  million). The shaded stretch of each slider is the training cases' range, from the least value
  among them to the greatest, laid along the thumb's travel, and beside a value outside it the page
  says so; where the value and the range's end it lies past would read the same, both are shown to
  as many more decimals as it takes to read apart. The sliders reach past that range to take in the
  dataset's out-of-range sets (thicker sections, higher angles of attack) and all 12 designs
  question 4's search found, 10 of which lie past it in camber (one of those also in α); every
  verified case lies inside the sliders. From the keyboard an arrow key steps a slider by a
  hundredth of its range and a page key by a tenth, in Firefox too, whose own step would take the
  camber from one end to the other.
- **S0-thin's prediction.** Lift and drag, each with its band S ± 1.96σ and how many cases that
  band held the CFD's value on, for the section's family: for a 4-digit section the test set's
  150 and for the 230 line the 230xx set's 30, counted from S0-thin's predictions made after the
  fact; for the 210, 220, 240 and 250 the camber study's 8 cases of that line, as the study reports
  it beside its answer. Then L/D, the ratio of the two predictions, which has no band of its own.
- **Lift and drag at every angle**: S0-thin run for the section and its Reynolds number at 37 angles
  of attack, every half degree of the slider's range, and drawn as a curve of each: dashed over a
  half degree where the trust gate flags the prediction at either end of it, and solid elsewhere;
  over its band S ± 1.96σ, mostly thinner than the line; with a dot at the design's own prediction.
  The axes stay put, so that what a reader sees move is the curve. They held every curve tried, its
  band included: checked once, outside the tests, on 23 December 2026, at the 16 corners of the
  sliders' box, at 3,000 4-digit sections drawn at random in it and at 100 sections of each 5-digit
  line. Above them the page says how many predictions it has just made (38, the design's own among
  them), how long they took and how many it has made since it was opened; a window resized is drawn
  again from the last ones. A change of a control takes about 10 ms in all on the development
  machine, and about 60 ms there with Chrome slowing the processor sixfold.
- **The trust gate**, on lift and on drag: its verdict, a possible result where it flags the
  prediction (σ or d past its threshold) and a trusted result where it does not, which is no
  promise that the prediction is right; its score g = max(σ/σ_95, d/d_95) with both ratios, and
  the signal that set it, with d, the mean distance to the 5 nearest training cases in S0-thin's
  scaled inputs. σ_95 and d_95 are the 95th percentiles of σ and d over S0-thin's validation
  predictions within the engineering tolerance, which all 50 are, in lift and in drag
  (`studies/camber/gate.json`). A ratio is shown to 3 decimals, or to as many more as it takes to
  order against 1 as the ratio does.
- **The nearest verified case**: the nearest of the 834 (the dataset's 790, question 4's 12 re-run
  candidates and the camber study's 32) by the Euclidean distance in S0-thin's inputs scaled by the
  training cases' extremes, the space of d, the first in the export's order on a tie; its name, set
  and design, its fine Cl and Cd with U_num (to two significant figures: some are under 1e-5), the
  CPU time its three grids took, and whether the dataset's stop rule flagged it, and why. The CPU
  time is not tested; checked once, outside the tests, on 23 December 2026, it was the sum of the
  three grids' solver seconds in the case's manifest at every one of the 834. At a design that was
  solved (a judged case, a candidate) that case is its own nearest, at distance 0. Away from the
  cases it is not tested; checked once, outside the tests, on 21 December 2026, the page's nearest
  case (its name, set, series, t, α, fine Cl and Cd, and distance) agreed with one worked out apart
  from it, from `thin_airfoil`'s inputs of the 834 cases in their manifests, at 415 designs: 400
  drawn at random across the sliders' box and 15 at its ends, m = 0 among them. Measured so, a
  5-digit section's nearest is most often a 4-digit case: of 2,000 designs drawn at random across
  the sliders' box, half of them 4-digit and a tenth on each 5-digit line, the nearest of a 5-digit
  one was a 4-digit case for 771 of the 983 and a case of its own line for 48.
- **The pressure around the section**: S2's Cp against the CFD's fine grid's, not at the sliders'
  design but at the nearest of the 162 cases S2's surface pressure was kept for (the test set's 150
  and question 4's 12 candidates), by the same distance as the nearest verified case; its name, set
  and design, its distance, and whether the stop rule flagged it, and why. All 162 are 4-digit
  sections, so a 5-digit design too is shown a 4-digit section's pressure. The first plot is Cp
  along the chord, suction upwards: the CFD's, S2's (its five members' mean) and S2's band
  S ± 1.96σ, σ the members' standard deviation. The two below it are S2's Cp less the CFD's on the
  upper surface and on the lower, both to one scale, larger than the first plot's at every case,
  because on the first plot the band is mostly thinner than the lines. Then the number of the
  section's 600 points at which the band holds the CFD's Cp: over the 150 test cases together, 94%
  of them. That count describes these data and answers nothing: the prereg's measure of S2's
  surface pressure is the L2 norm of its error over that of the CFD's. The sliders work before
  these data (3.5 MB) have come, and go on working where they do not come or are not the file
  whose SHA-256 `pressure.json` gives: the page then says so and shows no pressure. (Over plain
  HTTP from another machine a browser works out no SHA-256, and only the file's length is checked.)
- **The section**, drawn at its angle of attack by `demo/section.js`, a port of
  `foam_surrogate.geometry`: the 4-digit thickness, closed at the trailing edge as NASA's TMR
  closes it, at right angles to the 4-digit or 5-digit mean line. It is not tested; checked once,
  outside the tests, on 21 December 2026, its outline agreed with `geometry`'s surfaces to 1.1e-16
  at 121 stations of each of 65 sections (4-digit ones, a symmetric one among them, and each
  5-digit line at four thicknesses).
- **The section's dots**, which a reader drags, each to move the sliders it stands for: over the
  maximum camber, m and p; on the lower surface at 0.3 of the chord, t; at the trailing edge, α. A
  slider holds what a dot sets to its own range. A 5-digit section, whose mean line is one of five,
  has no dot to bend it. From a keyboard the sliders do what the dots do. Neither the dots nor the
  keys are tested; checked once, outside the tests, on 23 December 2026, in headless Chrome, with a
  mouse and, on screens 390 and 320 pixels wide, with touches: each moved its own sliders alone,
  stayed within a pixel of the pointer (the trailing edge's, which moves on an arc, within 4) and
  stopped at the sliders' ends; two fingers dragged two at once; the page did not scroll under a
  finger; the tilt did not jump where a pointer ahead of the quarter chord passed its level; a dot
  hidden while a finger held it moved nothing; and each key stepped each slider as above, in Chrome
  and in Firefox.

## Files

- `export.py` (`make demo`) writes, from committed files only, `demo/data/s0-thin.json`: S0-thin's
  three kernels (scikit-learn's log-scaled hyperparameters, from `studies/camber/fits/`), the
  scaling of its inputs, its gate's thresholds, the 500 training cases it was fitted to, each with
  its design and its fine Cl, Cd and Cm, and how many cases its band S ± 1.96σ held the fine value
  on (on each judged set, after the fact, and on the camber study's lines, as that study reports it
  beside its answer); and `demo/data/cases.json`: every verified case, the dataset's 790, question
  4's 12 re-run candidates and the camber study's 32, each with its design, its fine values, φ_ext
  and U_num, foam-verify's verdicts and the stop rule's, whether the stop rule flagged it, and why,
  and the CPU seconds its three grids took. It reads every source from one commit, the one HEAD
  names when it starts (it prints it), so it runs in a git checkout and an edit not yet committed
  does not reach the page; it refuses a fit or a gate whose SHA-256 is not the one the fit's record
  names, and a manifest whose cases are not the ones it was solved from, in order. Each file names
  its sources with their SHA-256.
- `pressure.py` writes the pressure panel's data, `demo/data/pressure.bin` (little-endian float32:
  at each of the 162 cases' 600 faces, its centre and Cp from the CFD, from S2 and from each of
  its members) and `demo/data/pressure.json` (its layout, its cases, its SHA-256 and its
  sources'). It takes its committed sources from the commit HEAD names, as `export.py` does, and
  reads what git does not hold: S2's kept predictions, each checked against the SHA-256 its
  committed record names, and the test cases' solutions, each checked against its manifest row;
  the candidates' CFD is question 4's committed `rerun/surfaces.csv`. So it runs only where those
  files are, and is not tested. Checked once, outside the tests, on 22 December 2026: run twice,
  it wrote the same bytes; S2's error in the surface pressure worked out from the binary is the
  one `predictions/S2-fine-500-fields.csv` gives on each test case, to 8.1e-7 of itself (a
  float32's rounding); the candidates' faces and both their Cp are `rerun/surfaces.csv`'s; the
  CFD's Cp integrated around each section gives its Cl to within 0.0009, which leaves out
  friction, and each member's its committed Cl on the test cases to within 0.0005; and a kept file
  that is another case's, is not numpy's or holds a number that is not finite was refused, as were
  a candidate's faces out of their order.
- `demo/model.js`, an ES module with no dependency: the thin-airfoil numbers of a design's mean
  line (a port of `thin_airfoil`), S0-thin rebuilt from `s0-thin.json`, its distance d to the
  training cases, the gate's score and flag, and L/D. `demo/package.json` tells Node, which the
  tests run, that the folder's `.js` files are ES modules.
- `demo/index.html`, `demo/app.js` and `demo/style.css`, the page; `demo/section.js`, its drawing of
  the section, and `demo/handles.js`, the dots on it; `demo/curves.js`, the live curves;
  `demo/pressure.js`, the pressure panel's data and its plots; `demo/plot.js`, what the plots share.
- `tests/test_demo_model.py`, with `tests/demo_model.mjs`, runs `model.js` under Node at every case
  with a committed prediction of S0-thin and holds its Cl, Cd and Cm, their spreads, d and L/D to
  those predictions. It is skipped where `node` is not found.
- `tests/test_demo_page.py`, with `tests/demo_page.mjs`, serves `demo/` on the loopback and drives
  the page in headless Chrome over its DevTools protocol, with no dependency: it sets the page's
  controls to each of the 322 cases with a committed prediction of S0-thin and to question 4's 12
  candidates, and holds the numbers the page shows to the committed files, all but those of the live
  curves and the pressure panel, which the next two tests hold, and the two that no test holds: the
  nearest case's CPU time and the time the live predictions took (the design; Cl, Cd, their bands,
  L/D and d to S0-thin's committed predictions, or at the candidates, which have none, to `model.js`
  run apart from the page; each gate's flag, score and signals to `scalar.Gate`; the bands'
  coverage; the training ranges, their marks on each slider, the shading Chrome paints from them
  against where the thumb stands at each end of the range, and where a value lies outside one, the
  words that say so; and the nearest case, there the case itself, to the manifest it was solved in,
  its U_num to two significant figures), each slider's range to the week's plan (and its step to any
  value) and the buttons' labels to the series and the lines, with the page's text outside its
  outputs the same at every design, each output under its words, the numbers in those words each
  from where the page takes it, the sentences that state the camber study's answer, what the data
  are and what the gate gives word for word in the text a reader sees, and the paragraph that says
  what each of the gate's verdicts means, whole, as a reader sees it at every design. It is skipped
  where `node` or Chrome is not found (the `CHROME` variable names a Chrome to use); Chrome runs
  with a temporary profile the test removes and with its background fetches and component updates
  switched off, is closed through its protocol, which on a run that finishes leaves none of its
  folders behind, and is given 90 s to answer each command and the driver 600 s in all. It also
  holds the page as it opens, before a control is touched: no output shown without a text, and every
  plot drawn.
- `tests/test_demo_curves.py` reads the live curves from the same run, at the same designs. It works
  S0-thin out in numpy from its committed fit and training cases, apart from `model.js` and from
  scikit-learn, holds that to the committed predictions, and holds to it every point of each curve
  and of its band, read back through the ticks and the labels of its axes as drawn; which stretches
  are dashed, to `scalar.Gate` (but for the two that end where test-046's lift, at 10°, lies too
  near the gate's threshold for rounding not to decide); and the dot to the design's own prediction
  and its verdict. The axes must read the same at every design, and the driver sets another control
  last from one to the next, so that a curve that follows only some of them is found stale. It holds
  the page's count of its predictions to the angles drawn, on opening and each time the driver gives
  a control another value, before it lets go of it. Nothing in the plots may be hidden, cut off or
  in the colour of the card behind them, and at the last design the curves are looked for on the
  screen.
- `tests/test_demo_pressure.py` reads the pressure panel from the same run, at the same designs, 172
  of which are not among the panel's cases. It holds the case shown, its design, flag and distance
  to the nearest worked out in Python from the manifests; every point of every curve, read back
  through the ticks and the labels of its axes as drawn, to `demo/data/pressure.bin`; the two lower
  plots' scale to one larger than the first's; the count of points the band holds; and the key's
  samples to the paint of the curves they name. Nothing in the plots may be hidden, cut off or in
  the colour of the card behind them, and no text may lie across a curve. At the last design it also
  looks for each curve on the screen, where a reader would meet it: under nothing but the other
  curves, the band filled.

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
designs over the box the page's sliders span (m 0 to 8%, p 0.2 to 0.6, t 8% to 24%, α −4° to
14°, Re 2 to 6 million; symmetric sections among them) and on each 5-digit line, `model.js`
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
