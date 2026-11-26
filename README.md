# foam-surrogate

Physics AI with error bars. An open pipeline that generates 2D airfoil RANS data with OpenFOAM, puts a
grid-convergence error bar on every case, trains surrogates on the data (a Gaussian process, an MLP
ensemble and an NVIDIA PhysicsNeMo Transolver) and judges them the way a CFD result is judged.

**Status: in development.** One result so far, the check of the data generator against NASA's
NACA 0012 case ([studies/naca0012](studies/naca0012/README.md)): at 10 degrees the extrapolated
lift is 0.2% below NASA's grid-converged value (after a measured factor for Mach 0.15) and the
extrapolated drag 0.6% above it, inside tolerances committed before any solver run. The rule for
stopping each run and the size of the dataset, 790 cases, are set from five timed cases in
[studies/timing](studies/timing/README.md). The 790 cases are drawn, solved and assessed in
[studies/dataset](studies/dataset/README.md), each with its own grid study and the stop rule's
verdicts in the dataset's manifest; there is no surrogate result yet.
Numbers appear in this README only once they are committed with the build, settings and machine
behind them.

## Questions

1. Is the surrogate's error bigger than the CFD's own numerical uncertainty?
2. Can a surrogate trained on coarse-mesh data beat the coarse CFD it learned from?
3. Does it know when it is wrong?
4. Does its optimum survive a re-run in CFD?

## Builds on

- [foam-verify](https://github.com/Cskar10/foam-verify) `v0.1.0`: the grid convergence index and the
  ASME V&V 20 checks.
- NASA's Turbulence Modeling Resource NACA 0012 verification case, the check on the data generator.
- AirfRANS (Bonnet et al., NeurIPS 2022 Datasets and Benchmarks), whose airfoil RANS set-up the data
  follows.
- NVIDIA PhysicsNeMo and Transolver (Wu et al., ICML 2024).

## Set-up

```bash
uv sync          # core: numpy and foam-verify
make ci          # ruff and pytest
make naca0012    # the NACA 0012 check again, from the committed runs (no solver)
make timing      # the stop rule and the dataset size, from the committed runs (no solver)
make setup-ml    # optional: PyTorch, PhysicsNeMo and scikit-learn (several GB)
make gpu-check   # one Transolver forward and backward pass on the GPU
```

## Licence

MIT, see [LICENSE](LICENSE).
