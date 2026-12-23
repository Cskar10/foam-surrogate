/**
 * S0-thin in the browser: the camber study's Gaussian process (studies/camber/), rebuilt from
 * its committed kernels and the 500 cases it was trained on (demo/data/s0-thin.json, written by
 * studies/demo/export.py), in JavaScript's float64. A JavaScript number is a double, as numpy's
 * float64 is; S0-thin does not survive float32 (studies/demo/README.md).
 *
 * A design is { family, m, p, t, alpha_deg, reynolds }: family "4-digit" with its maximum
 * camber m and its position p, or a 5-digit simple mean line, "210xx" to "250xx", with m and p
 * null; t the thickness, alpha_deg the angle of attack in degrees and reynolds the Reynolds
 * number. S0-thin takes five inputs of it (INPUTS): the zero-lift angle and the quarter-chord
 * moment of its mean line in thin-airfoil theory (a port of foam_surrogate.thin_airfoil), t,
 * alpha and log10 Re, each scaled by the training cases' extremes and not clipped.
 *
 * No dependency: the page imports this module, and the tests run it under Node.
 */

/** S0-thin's inputs, in their column order (thin_airfoil.INPUTS). */
export const INPUTS = ["zero_lift_deg", "moment", "t", "alpha_deg", "log10_reynolds"];

/** The 5-digit series' simple mean lines, each [r, k1], as geometry.MEAN_LINES gives them. */
export const MEAN_LINES = {
  210: [0.058, 361.4],
  220: [0.126, 51.64],
  230: [0.2025, 15.957],
  240: [0.29, 6.643],
  250: [0.391, 3.23],
};

/** Gauss-Legendre points on each piece of a mean line (thin_airfoil.POINTS). */
const POINTS = 64;
/** The nearest training cases whose mean distance is d (scalar.NEAREST). */
const NEAREST = 5;
/** The quantities S0-thin predicts (scalar.QUANTITIES). */
const QUANTITIES = ["Cl", "Cd", "Cm"];
/** What scikit-learn's GaussianProcessRegressor adds to its kernel matrix's diagonal (alpha). */
const JITTER = 1e-10;
const SQRT5 = Math.sqrt(5);

/** The n-point Gauss-Legendre rule on [-1, 1], its nodes by Newton's iteration. */
function gaussLegendre(n) {
  const nodes = new Float64Array(n);
  const weights = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let z = Math.cos((Math.PI * (i + 0.75)) / (n + 0.5));
    let slope = 0;
    for (let step = 0; step < 100; step++) {
      let p1 = 1;
      let p2 = 0;
      for (let j = 1; j <= n; j++) {
        const p3 = p2;
        p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      slope = (n * (z * p1 - p2)) / (z * z - 1);
      const previous = z;
      z = previous - p1 / slope;
      if (Math.abs(z - previous) <= 1e-16) break;
    }
    nodes[i] = -z;
    weights[i] = 2 / ((1 - z * z) * slope * slope);
  }
  return [nodes, weights];
}

const [NODES, WEIGHTS] = gaussLegendre(POINTS);

/** A design's mean line: its slope at x on the section, and where its formula changes. */
function meanLine(design) {
  if (design.family === "4-digit") {
    const { m, p } = design;
    const fore = (2 * m) / (p * p);
    const aft = 2 * (m / ((1 - p) * (1 - p)));
    return { knot: p, slope: (x) => (x <= p ? fore * (p - x) : aft * (p - x)) };
  }
  const line = /^(\d{3})xx$/.exec(design.family)?.[1];
  if (!(line in MEAN_LINES)) {
    throw new Error(`not a family of the 4-digit or 5-digit series: ${design.family}`);
  }
  const [r, k1] = MEAN_LINES[line];
  const k = k1 / 6;
  return {
    knot: r,
    slope: (x) => (x < r ? k * (3 * (x * x) - 6 * r * x + r * r * (3 - r)) : -k * r ** 3),
  };
}

/**
 * A design's mean line in thin-airfoil theory (thin_airfoil.numbers): its zero-lift angle in
 * degrees, its moment coefficient about the quarter chord and its design lift coefficient, by
 * Gauss-Legendre quadrature in theta on each piece of the line.
 */
export function thinAirfoil(design) {
  if (design.family === "4-digit" && design.m === 0) {
    return { zeroLiftDeg: 0, moment: 0, designLift: 0 };
  }
  const { knot, slope } = meanLine(design);
  const split = Math.acos(1 - 2 * knot);
  const integrals = [0, 0, 0]; // of slope, slope cos(theta) and slope cos(2 theta)
  for (const [a, b] of [
    [0, split],
    [split, Math.PI],
  ]) {
    const half = 0.5 * (b - a);
    const middle = 0.5 * (b + a);
    const sums = [0, 0, 0];
    for (let i = 0; i < POINTS; i++) {
      const theta = half * NODES[i] + middle;
      const weighted = WEIGHTS[i] * slope(0.5 * (1 - Math.cos(theta)));
      for (let n = 0; n < 3; n++) sums[n] += weighted * Math.cos(n * theta);
    }
    for (let n = 0; n < 3; n++) integrals[n] += half * sums[n];
  }
  const a1 = (2 / Math.PI) * integrals[1];
  const a2 = (2 / Math.PI) * integrals[2];
  const zeroLift = -(((integrals[1] - integrals[0]) / Math.PI) * (180 / Math.PI));
  // + 0: a symmetric line's -0 is 0.
  return {
    zeroLiftDeg: zeroLift + 0,
    moment: (Math.PI / 4) * (a2 - a1) + 0,
    designLift: Math.PI * a1 + 0,
  };
}

/** A design's five inputs, unscaled, in INPUTS' order. */
export function inputs(design) {
  const { zeroLiftDeg, moment } = thinAirfoil(design);
  return [zeroLiftDeg, moment, design.t, design.alpha_deg, Math.log10(design.reynolds)];
}

/** A table of the export ({ columns, rows }) as one object a row. */
export function records(table) {
  return table.rows.map((row) => Object.fromEntries(table.columns.map((c, k) => [c, row[k]])));
}

export function euclidean(a, b) {
  let sum = 0;
  for (let k = 0; k < a.length; k++) sum += (a[k] - b[k]) ** 2;
  return Math.sqrt(sum);
}

/** The Matérn 5/2 kernel at distance r in inputs divided by their length scales. */
function matern(r) {
  const k = r * SQRT5;
  return (1 + k + (k * k) / 3) * Math.exp(-k);
}

/**
 * One quantity's posterior, as fit.predict_s0 rebuilds it in scikit-learn: the kernel
 * c Matérn_5/2(length scales) + white noise at its fitted theta (log c, the five log length
 * scales, log noise), the labels normalised by their mean and standard deviation (normalize_y),
 * K + JITTER I factored as L L^T (the Cholesky factor), and the weights K^-1 y.
 */
class Posterior {
  constructor(theta, x, labels) {
    const n = x.length;
    this.n = n;
    this.c = Math.exp(theta[0]);
    this.scales = theta.slice(1, 6).map(Math.exp);
    this.noise = Math.exp(theta[6]);
    let sum = 0;
    for (const y of labels) sum += y;
    this.mean = sum / n;
    let squares = 0;
    for (const y of labels) squares += (y - this.mean) ** 2;
    this.std = Math.sqrt(squares / n);
    this.u = x.map((row) => this.divided(row));

    const L = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < i; j++) L[i * n + j] = this.c * matern(euclidean(this.u[i], this.u[j]));
      L[i * n + i] = this.c + this.noise + JITTER;
    }
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let s = L[i * n + j];
        for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
        if (i === j) {
          if (!(s > 0)) throw new Error("the kernel matrix is not positive definite");
          L[i * n + i] = Math.sqrt(s);
        } else {
          L[i * n + j] = s / L[j * n + j];
        }
      }
    }
    this.L = L;
    const z = this.forward(labels.map((y) => (y - this.mean) / this.std));
    const weights = new Float64Array(n);
    for (let i = n - 1; i >= 0; i--) {
      let s = z[i];
      for (let k = i + 1; k < n; k++) s -= L[k * n + i] * weights[k];
      weights[i] = s / L[i * n + i];
    }
    this.weights = weights;
  }

  /** Scaled inputs divided by the length scales. */
  divided(x) {
    return x.map((value, k) => value / this.scales[k]);
  }

  /** L^-1 b, by forward substitution. */
  forward(b) {
    const { n, L } = this;
    const z = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = b[i];
      for (let k = 0; k < i; k++) s -= L[i * n + k] * z[k];
      z[i] = s / L[i * n + i];
    }
    return z;
  }

  /**
   * The prediction at scaled inputs x: the posterior mean, and the predictive standard deviation
   * with the noise term included, sqrt(c + noise - |L^-1 k|^2), its variance taken as zero where
   * rounding makes it negative, as scikit-learn takes it; both in the labels' units.
   */
  predict(x) {
    const u = this.divided(x);
    const k = new Float64Array(this.n);
    let sum = 0;
    for (let i = 0; i < this.n; i++) {
      k[i] = this.c * matern(euclidean(u, this.u[i]));
      sum += k[i] * this.weights[i];
    }
    const v = this.forward(k);
    let squares = 0;
    for (let i = 0; i < this.n; i++) squares += v[i] * v[i];
    const variance = Math.max(this.c + this.noise - squares, 0);
    return { mean: this.std * sum + this.mean, sigma: Math.sqrt(variance * (this.std * this.std)) };
  }
}

/** S0-thin, built from the export's data: its training cases' inputs and posteriors at load. */
export class S0Thin {
  constructor(data) {
    this.low = data.scaling.low;
    this.high = data.scaling.high;
    this.gate = data.gate;
    const train = records(data.train);
    this.train = train.map((row) => this.scaled(inputs(row)));
    this.posteriors = Object.fromEntries(
      QUANTITIES.map((q) => [
        q,
        new Posterior(
          data.kernels[q].theta,
          this.train,
          train.map((row) => row[`${q}_fine`]),
        ),
      ]),
    );
  }

  /** Inputs mapped by the training cases' extremes, low to 0 and high to 1, not clipped. */
  scaled(raw) {
    return raw.map((value, k) => (value - this.low[k]) / (this.high[k] - this.low[k]));
  }

  /** d: the mean distance from scaled inputs to those of the nearest training cases. */
  distance(x) {
    const apart = this.train.map((xt) => euclidean(x, xt)).sort((a, b) => a - b);
    let sum = 0;
    for (let k = 0; k < NEAREST; k++) sum += apart[k];
    return sum / NEAREST;
  }

  /**
   * A design's prediction: d; Cl, Cd and, unless `quantities` leaves it out, Cm, each its mean and
   * sigma; L/D, the means' Cl/Cd; and the gate on lift and on drag (scalar.Gate): each signal over
   * its threshold, sigma over sigma_95 and d over d_95, their larger the score g, and the
   * prediction flagged when g > 1.
   */
  predict(design, quantities = QUANTITIES) {
    const x = this.scaled(inputs(design));
    const out = { d: this.distance(x) };
    for (const q of quantities) out[q] = this.posteriors[q].predict(x);
    out.liftToDrag = out.Cl.mean / out.Cd.mean;
    out.gate = {};
    for (const [q, { sigma_95, d_95 }] of Object.entries(this.gate)) {
      const sigma = out[q].sigma / sigma_95;
      const d = out.d / d_95;
      const score = Math.max(sigma, d);
      out.gate[q] = { sigma, d, score, flagged: score > 1 };
    }
    return out;
  }
}
