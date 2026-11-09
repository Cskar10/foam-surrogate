"""OpenFOAM case files for steady incompressible flow over an airfoil (``simpleFoam``).

Unit chord and unit freestream speed, so the kinematic viscosity is 1/Re. The angle of attack
turns the freestream, not the mesh. Spalart-Allmaras, fully turbulent, integrated to the wall
(no wall functions), with second-order convection for the momentum and the turbulence variable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

#: Spalart-Allmaras cv1; the eddy viscosity is nuTilda * chi^3 / (chi^3 + cv1^3).
CV1 = 7.1


@dataclass(frozen=True)
class Flow:
    """Freestream conditions and how long to iterate."""

    reynolds: float
    alpha_deg: float
    nu_tilda_ratio: float = 3.0  # freestream nuTilda / nu, as NASA TMR recommends
    iterations: int = 4000  # SIMPLE iterations; convergence is judged afterwards, from the forces
    span: float = 1.0  # thickness of the one-cell mesh, the reference area per unit chord

    def __post_init__(self) -> None:
        if self.reynolds <= 0.0:
            raise ValueError("Reynolds number must be positive")
        if abs(self.alpha_deg) >= 90.0:
            raise ValueError("angle of attack must be within +-90 degrees")

    @property
    def nu(self) -> float:
        return 1.0 / self.reynolds

    @property
    def direction(self) -> tuple[float, float]:
        a = math.radians(self.alpha_deg)
        return math.cos(a), math.sin(a)


_BANNER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
// Written by foam-surrogate. Unit chord, unit freestream speed.

"""


def _foam(cls: str, obj: str, body: str) -> str:
    return _BANNER.format(cls=cls, obj=obj) + body.strip() + "\n"


def _vec(x: float, y: float, z: float = 0.0) -> str:
    return f"({x:.16g} {y:.16g} {z:.16g})"


def control_dict(flow: Flow) -> str:
    cx, sy = flow.direction
    return _foam(
        "dictionary",
        "controlDict",
        f"""
application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {flow.iterations};
deltaT          1;
writeControl    timeStep;
writeInterval   {flow.iterations};
purgeWrite      1;
writeFormat     ascii;
writePrecision  12;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable false;

functions
{{
    forceCoeffs
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        log             no;
        patches         (airfoil);
        rho             rhoInf;
        rhoInf          1;
        magUInf         1;
        lRef            1;
        Aref            {flow.span:.16g};
        CofR            (0.25 0 0);
        liftDir         {_vec(-sy, cx)};
        dragDir         {_vec(cx, sy)};
        pitchAxis       (0 0 -1);   // nose-up positive
        coefficients    (Cd Cl CmPitch);
    }}

    // Pressure and viscous parts of the force, at the end of the run.
    forces
    {{
        type            forces;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   {flow.iterations};
        log             no;
        patches         (airfoil);
        rho             rhoInf;
        rhoInf          1;
        CofR            (0.25 0 0);
    }}

    residuals
    {{
        type            solverInfo;
        libs            (utilityFunctionObjects);
        fields          (p U nuTilda);
        writeControl    timeStep;
        writeInterval   10;
        log             no;
    }}

    wallShearStress
    {{
        type            wallShearStress;
        libs            (fieldFunctionObjects);
        patches         (airfoil);
        writeControl    writeTime;
        log             no;
    }}

    yPlus
    {{
        type            yPlus;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        log             yes;
    }}

    surface
    {{
        type            surfaces;
        libs            (sampling);
        writeControl    writeTime;
        surfaceFormat   raw;
        fields          (p wallShearStress);
        interpolationScheme cell;
        surfaces
        {{
            airfoil
            {{
                type        patch;
                patches     (airfoil);
                interpolate false;
            }}
        }}
    }}
}}
""",
    )


def fv_schemes() -> str:
    return _foam(
        "dictionary",
        "fvSchemes",
        """
ddtSchemes
{
    default         steadyState;
}

gradSchemes
{
    default         Gauss linear;
}

divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,nuTilda) bounded Gauss linearUpwind grad(nuTilda);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         corrected;
}

wallDist
{
    method          meshWave;
}
""",
    )


def fv_solution() -> str:
    return _foam(
        "dictionary",
        "fvSolution",
        """
solvers
{
    p
    {
        solver          GAMG;
        smoother        DICGaussSeidel;
        tolerance       1e-12;
        relTol          0.05;
    }

    "(U|nuTilda)"
    {
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-14;
        relTol          0.01;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 0;
    consistent      yes;
}

// The Spalart-Allmaras production term is explicit and its destruction term implicit. With a
// relaxation factor of 0.7 or more on nuTilda the iteration settles into a two-iteration cycle
// (drag flips by up to 0.2%) whose mean is not the steady solution; at 0.5 it converges.
relaxationFactors
{
    equations
    {
        U               0.9;
        nuTilda         0.5;
    }
}

cache
{
    grad(U);
}
""",
    )


def transport_properties(flow: Flow) -> str:
    return _foam(
        "dictionary",
        "transportProperties",
        f"""
transportModel  Newtonian;
nu              {flow.nu:.16g};   // 1 / Re
""",
    )


def turbulence_properties() -> str:
    return _foam(
        "dictionary",
        "turbulenceProperties",
        """
simulationType  RAS;

RAS
{
    RASModel        SpalartAllmaras;
    turbulence      on;
    printCoeffs     on;
}
""",
    )


def _field(cls: str, obj: str, dimensions: str, internal: str, patches: dict[str, str]) -> str:
    blocks = "".join(f"    {name}\n    {{\n{body}    }}\n" for name, body in patches.items())
    return _foam(
        cls,
        obj,
        f"""
dimensions      {dimensions};

internalField   uniform {internal};

boundaryField
{{
{blocks}}}
""",
    )


_EMPTY = "        type            empty;\n"


def velocity(flow: Flow) -> str:
    cx, sy = flow.direction
    u = _vec(cx, sy)
    return _field(
        "volVectorField",
        "U",
        "[0 1 -1 0 0 0 0]",
        u,
        {
            "airfoil": "        type            noSlip;\n",
            "farfield": (
                "        type            freestreamVelocity;\n"
                f"        freestreamValue uniform {u};\n"
                f"        value           uniform {u};\n"
            ),
            "frontAndBack": _EMPTY,
        },
    )


def pressure() -> str:
    return _field(
        "volScalarField",
        "p",
        "[0 2 -2 0 0 0 0]",
        "0",
        {
            "airfoil": "        type            zeroGradient;\n",
            "farfield": (
                "        type            freestreamPressure;\n"
                "        freestreamValue uniform 0;\n"
                "        value           uniform 0;\n"
            ),
            "frontAndBack": _EMPTY,
        },
    )


def nu_tilda(flow: Flow) -> str:
    value = f"{flow.nu_tilda_ratio * flow.nu:.16g}"
    return _field(
        "volScalarField",
        "nuTilda",
        "[0 2 -1 0 0 0 0]",
        value,
        {
            "airfoil": "        type            fixedValue;\n        value           uniform 0;\n",
            "farfield": (
                "        type            freestream;\n"
                f"        freestreamValue uniform {value};\n"
                f"        value           uniform {value};\n"
            ),
            "frontAndBack": _EMPTY,
        },
    )


def nut(flow: Flow) -> str:
    chi3 = flow.nu_tilda_ratio**3
    value = f"{flow.nu_tilda_ratio * flow.nu * chi3 / (chi3 + CV1**3):.16g}"
    return _field(
        "volScalarField",
        "nut",
        "[0 2 -1 0 0 0 0]",
        value,
        {
            "airfoil": "        type            fixedValue;\n        value           uniform 0;\n",
            "farfield": (
                "        type            freestream;\n"
                f"        freestreamValue uniform {value};\n"
                f"        value           uniform {value};\n"
            ),
            "frontAndBack": _EMPTY,
        },
    )


def write(case: str | Path, flow: Flow) -> Path:
    """Write ``system``, ``constant`` (without the mesh) and ``0`` under ``case``."""
    case = Path(case)
    files = {
        "system/controlDict": control_dict(flow),
        "system/fvSchemes": fv_schemes(),
        "system/fvSolution": fv_solution(),
        "constant/transportProperties": transport_properties(flow),
        "constant/turbulenceProperties": turbulence_properties(),
        "0/U": velocity(flow),
        "0/p": pressure(),
        "0/nuTilda": nu_tilda(flow),
        "0/nut": nut(flow),
    }
    for relative, text in files.items():
        path = case / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="ascii")
    return case
