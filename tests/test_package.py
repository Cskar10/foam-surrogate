"""The package imports, and the pinned foam-verify assesses a grid study as this project will."""

import math

import foam_verify
from foam_verify.gci import GridSequence, grid_convergence

import foam_surrogate

# The airfoil mesh family: three levels, r = sqrt(2) in each direction, one structured sequence.
H = [1.0, math.sqrt(2.0), 2.0]


def second_order(phi_ext: float, c: float) -> list[float]:
    """An exactly second-order quantity phi = phi_ext + c h^2 on the family, finest first."""
    return [phi_ext + c * h**2 for h in H]


def test_version():
    assert foam_surrogate.__version__ == "0.1.0.dev0"


def test_foam_verify_is_pinned_release():
    assert foam_verify.__version__ == "0.1.0"


def test_root_two_family_recovers_second_order():
    # Drag-like numbers, 0.5% off on the fine level: p = 2, phi_ext back, Fs = 1.25, clean pass.
    values = second_order(0.00809, 0.00004)

    result = grid_convergence(values, h=H, grid_sequence=GridSequence.STRUCTURED)

    assert result.clean_pass
    assert result.richardson is not None
    assert math.isclose(result.richardson.p, 2.0, rel_tol=1e-9)
    assert math.isclose(result.richardson.phi_ext, 0.00809, rel_tol=1e-9)
    assert result.richardson.safety_factor == 1.25


def test_asymptotic_check_compares_relative_errors():
    # The asymptotic-range ratio GCI_32 / (r21^p GCI_21) compares relative GCIs, so an exactly
    # second-order sequence gives phi_1 / phi_2, not 1. With the medium level 20% off that is
    # 0.83, outside [0.9, 1.1], and the clean pass is withheld. Coarse-level drag can be that far
    # off, so the dataset's verdict counts will show this.
    values = second_order(0.0081, 0.002)

    result = grid_convergence(values, h=H, grid_sequence=GridSequence.STRUCTURED)

    assert not result.clean_pass
    assert result.richardson is not None
    assert math.isclose(result.richardson.p, 2.0, rel_tol=1e-9)
    assert result.richardson.asymptotic_ratio is not None
    assert math.isclose(result.richardson.asymptotic_ratio, values[0] / values[1], rel_tol=1e-9)
