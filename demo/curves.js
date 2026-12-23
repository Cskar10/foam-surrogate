/**
 * S0-thin's lift and drag of a section at every angle of attack, worked out in the page again on
 * each change of a control, and their two plots.
 */

import { MINUS, scale } from "./plot.js";

/** The angles of attack a section is predicted at, in degrees: every half degree of the slider. */
const ANGLES = Array.from({ length: 37 }, (_, k) => -4 + k / 2);
/** The angles the plots label. */
const LABELLED = [-4, 0, 4, 8, 12];
/**
 * Each plot's axis, its ends and its labels. They stay put, so that what a reader sees move is the
 * curve; they held that of every section tried across the sliders' ranges (studies/demo/README.md).
 */
const AXES = {
  Cl: { low: -0.5, high: 2.5, labels: ["0", "1", "2"] },
  Cd: { low: 0.005, high: 0.055, labels: ["0.01", "0.02", "0.03", "0.04", "0.05"] },
};
/** The drawing's height and the plot's margins in it, in CSS pixels, beside the axes' labels. */
const HEIGHT = 190;
const LEFT = 36;
const RIGHT = 8;
const TOP = 8;
const BOTTOM = HEIGHT - 22;

/** S0-thin's predictions of some quantities of a design's section, each beside its angle. */
export function sweep(model, design, quantities) {
  return ANGLES.map((alpha) => ({
    alpha,
    ...model.predict({ ...design, alpha_deg: alpha }, quantities),
  }));
}

/**
 * Draws a quantity's curve (sweep) in an SVG as wide as the page gives it: solid where the trust
 * gate calls the predictions trusted, and dashed over each stretch between two angles where it
 * flags the one at either end; over its band, `width` standard deviations to each side; and a dot
 * at `now`, the prediction of the design itself beside its angle.
 */
export function drawCurve(svg, q, curve, now, width) {
  svg.setAttribute("height", HEIGHT);
  const { low, high, labels } = AXES[q];
  const right = svg.getBoundingClientRect().width - RIGHT;
  const across = scale(ANGLES[0], ANGLES.at(-1), LEFT, right);
  const up = scale(low, high, BOTTOM, TOP);
  const place = (alpha, value) => `${across(alpha).toFixed(2)} ${up(value).toFixed(2)}`;
  const angles = LABELLED.map((alpha) => {
    const x = across(alpha).toFixed(2);
    return `<g data-tick="x"><line x1="${x}" x2="${x}" y1="${TOP}" y2="${BOTTOM}" />
      <text x="${x}" y="${BOTTOM + 16}">${String(alpha).replace("-", MINUS)}°</text></g>`;
  });
  const values = labels.map((label) => {
    const y = up(Number(label)).toFixed(2);
    return `<g data-tick="y"><line x1="${LEFT}" x2="${right}" y1="${y}" y2="${y}" />
      <text x="${LEFT - 6}" y="${y}">${label}</text></g>`;
  });
  const edge = (side) =>
    curve.map((at) => place(at.alpha, at[q].mean + side * width * at[q].sigma));
  const band = [...edge(1), ...edge(-1).reverse()];
  const line = curve.map((at) => place(at.alpha, at[q].mean));
  const runs = { trusted: [], possible: [] };
  let last;
  for (let k = 1; k < curve.length; k++) {
    const flagged = curve[k - 1].gate[q].flagged || curve[k].gate[q].flagged;
    const verdict = flagged ? "possible" : "trusted";
    if (verdict !== last) runs[verdict].push(`M ${line[k - 1]}`);
    runs[verdict].push(`L ${line[k]}`);
    last = verdict;
  }
  const paths = Object.entries(runs)
    .filter(([, run]) => run.length > 0)
    .map(([verdict, run]) => `<path class="${verdict}" d="${run.join(" ")}" />`);
  const [x, y] = place(now.alpha, now[q].mean).split(" ");
  svg.innerHTML = `${angles.join("")}<g data-chart="${q}">${values.join("")}
    <path class="band" d="M ${band.join(" L ")} Z" />${paths.join("")}
    <line class="now" x1="${x}" x2="${x}" y1="${TOP}" y2="${BOTTOM}" />
    <circle class="dot${now.gate[q].flagged ? " flagged" : ""}" cx="${x}" cy="${y}" r="6" />
  </g>`;
}
