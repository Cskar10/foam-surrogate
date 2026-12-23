/**
 * A section's outline for the demo page's drawing: a port of foam_surrogate.geometry, the
 * formulas the CFD grids were built from. The thickness is the NACA 4-digit polynomial closed at
 * the trailing edge as NASA's Turbulence Modeling Resource closes its NACA 0012 (evaluated out to
 * x = CLOSURE, where it reaches zero, and scaled back to unit chord), laid at right angles to the
 * mean line: the 4-digit line of a section's m and p, or one of the five simple mean lines of the
 * 5-digit series. Only the section itself is drawn, so the mean line's extension ahead of the
 * leading edge and behind the trailing edge, which the grid generator uses, is left out.
 *
 * A design is the page's: { family, m, p, t }, family "4-digit" or "210xx" to "250xx".
 */

import { MEAN_LINES } from "./model.js";

/** The x at which the thickness polynomial closes (geometry.CLOSURE). */
const CLOSURE = 1.008930411365;
const A0 = 0.2969;
const A1 = -0.126;
const A2 = -0.3516;
const A3 = 0.2843;
const A4 = -0.1015;

/** Half the thickness at chord fraction x of a section t thick (geometry.half_thickness). */
export function halfThickness(x, t) {
  if (x <= 0 || x >= 1) return 0;
  const xs = CLOSURE * x;
  const poly = A0 * Math.sqrt(xs) + xs * (A1 + xs * (A2 + xs * (A3 + xs * A4)));
  return Math.max(((5 * t) / CLOSURE) * poly, 0);
}

/** The mean line's height and slope at x on the section (Naca4.camber and Naca5.camber). */
export function camber(design, x) {
  if (design.family === "4-digit") {
    const { m, p } = design;
    if (m === 0) return [0, 0];
    if (x <= p) return [(m / p ** 2) * (2 * p * x - x ** 2), ((2 * m) / p ** 2) * (p - x)];
    const q = m / (1 - p) ** 2;
    return [q * (1 - 2 * p + 2 * p * x - x ** 2), 2 * q * (p - x)];
  }
  const [r, k1] = MEAN_LINES[design.family.slice(0, 3)];
  const k = k1 / 6;
  if (x < r) {
    return [
      k * (x ** 3 - 3 * r * x ** 2 + r ** 2 * (3 - r) * x),
      k * (3 * x ** 2 - 6 * r * x + r ** 2 * (3 - r)),
    ];
  }
  return [k * r ** 3 * (1 - x), -k * r ** 3];
}

/**
 * The section's outline at n + 1 stations spaced by the cosine, x = (1 - cos(pi i / n)) / 2: its
 * upper and lower surfaces and its mean line, each a list of [x, y] from the leading edge to the
 * trailing edge (geometry's surface: the half thickness at right angles to the mean line).
 */
export function outline(design, n = 120) {
  const upper = [];
  const lower = [];
  const line = [];
  for (let i = 0; i <= n; i++) {
    const x = 0.5 * (1 - Math.cos((Math.PI * i) / n));
    const yt = halfThickness(x, design.t);
    const [yc, slope] = camber(design, x);
    const theta = Math.atan(slope);
    upper.push([x - yt * Math.sin(theta), yc + yt * Math.cos(theta)]);
    lower.push([x + yt * Math.sin(theta), yc - yt * Math.cos(theta)]);
    line.push([x, yc]);
  }
  return { upper, lower, line };
}

/**
 * A point of the section in the drawing at its angle of attack: turned nose up by alpha (in
 * radians) about the quarter chord, the flow from the left, and y downward as the SVG has it. It is
 * its own inverse: a point of the drawing turned so is that point of the section.
 */
export function turned([x, y], alpha) {
  const cos = Math.cos(alpha);
  const sin = Math.sin(alpha);
  return [0.25 + (x - 0.25) * cos + y * sin, (x - 0.25) * sin - y * cos];
}
