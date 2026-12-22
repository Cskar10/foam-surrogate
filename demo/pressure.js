/**
 * The pressure panel's data and its plots: Cp around the section of one of the cases S2's pressure
 * was kept for, S2's against the CFD's (demo/data/pressure.json and pressure.bin, written by
 * studies/demo/pressure.py). S2 does not run in the page: this is what it predicted.
 */

/** The page's minus sign. */
const MINUS = "\u2212";
/** The plots' margins, in CSS pixels, beside the axes' labels. */
const LEFT = 52;
const RIGHT = 14;
/**
 * Each plot's title, and its place and height in the drawing: Cp, then S2 less the CFD. The two
 * below are tall enough to be to a larger scale than the first at every case, S2's worst included.
 */
const CP = { name: "Cp", title: "Pressure coefficient, suction up", top: 24, height: 200 };
const APART = [
  { name: "upper", title: "S2 \u2212 CFD, upper surface", top: 260, height: 100 },
  { name: "lower", title: "S2 \u2212 CFD, lower surface", top: 396, height: 100 },
];
/** The bottom of the lowest plot, and the drawing's height with the chord's labels below it. */
const BOTTOM = 496;
const HEIGHT = 536;

/** The panel's data: pressure.json, which says how pressure.bin is laid out, and its bytes. */
export class Pressures {
  constructor(index, bytes) {
    this.index = index;
    this.numbers = new DataView(bytes);
  }

  /**
   * The data, refused unless the bytes are the ones the index names by their SHA-256: a file cut
   * short, or one a browser kept from another version of the page, would draw one case's pressure
   * under another's name. Browsers give a digest to pages from HTTPS or from their own machine
   * alone; elsewhere only the file's length is checked.
   */
  static async of(index, bytes) {
    const whole = 4 * index.cases.length * index.columns.length * index.faces;
    const digest = await crypto.subtle?.digest("SHA-256", bytes);
    const hex = digest && [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0"));
    if (bytes.byteLength !== whole || (hex && hex.join("") !== index.sha256)) {
      throw new Error(`${index.file} is not the file expected`);
    }
    return new Pressures(index, bytes);
  }

  /** A case's column, a number a face, in the section's order. */
  column(name, column) {
    const { cases, columns, faces } = this.index;
    const first = (cases.indexOf(name) * columns.length + columns.indexOf(column)) * faces;
    return Array.from({ length: faces }, (_, k) => this.numbers.getFloat32(4 * (first + k), true));
  }

  /**
   * A case's x, the CFD's Cp and S2's at each face, and the half width of S2's band there: `width`
   * standard deviations of its members' Cp, n - 1 in their divisor as scalar.ensemble has it.
   */
  surface(name, width) {
    const members = this.index.columns
      .filter((column) => column.startsWith("Cp_S2_"))
      .map((column) => this.column(name, column));
    const half = members[0].map((_, k) => {
      const mean = members.reduce((sum, member) => sum + member[k], 0) / members.length;
      const squares = members.reduce((sum, member) => sum + (member[k] - mean) ** 2, 0);
      return width * Math.sqrt(squares / (members.length - 1));
    });
    const [x, cfd, s2] = ["x", "Cp_CFD", "Cp_S2"].map((column) => this.column(name, column));
    return { x, cfd, s2, half };
  }
}

/** The scale that takes low to `from` and high to `to`, in pixels. */
function scale(low, high, from, to) {
  return (value) => from + ((value - low) / (high - low)) * (to - from);
}

/**
 * The labels of an axis from low to high: the multiples of a round step (1, 2 or 5 of a power of
 * ten) that lie on it, the step the widest that puts at least `count` of them there, 10 at most.
 */
function rounded(low, high, count) {
  const widest = Math.floor(Math.log10(high - low));
  for (const power of [widest, widest - 1]) {
    for (const times of [5, 2, 1]) {
      const step = times * 10 ** power;
      const first = Math.ceil(low / step);
      const labels = Math.floor(high / step) - first + 1;
      if (labels >= count) {
        const decimals = Math.max(0, -power);
        return Array.from({ length: labels }, (_, k) => ((first + k) * step).toFixed(decimals));
      }
    }
  }
}

/** The least and the greatest of some lists' numbers, with a margin of a share of their span. */
function extent(lists, margin) {
  const low = Math.min(...lists.map((list) => Math.min(...list)));
  const high = Math.max(...lists.map((list) => Math.max(...list)));
  return [low - margin * (high - low), high + margin * (high - low)];
}

/**
 * One plot: its title, its ticks, and the band, the CFD's curve and S2's, in that order. The faces
 * run forwards to the frontmost one and back from it, so the band is an outline on each side of
 * that one: the first starts along the band's lower edge (-1) and the second along its upper (1),
 * which turns both one way, so that where they overlap both stay filled.
 */
function plot({ name, title, top, height }, { across, right, up, labels, x, middle, half, cfd }) {
  const run = (points) => `M ${points.join(" L ")}`;
  const place = (xs, values) =>
    xs.map((value, k) => `${across(value).toFixed(2)} ${up(values[k]).toFixed(2)}`);
  const edge = (side) =>
    place(
      x,
      middle.map((value, k) => value + side * half[k]),
    );
  const front = x.indexOf(Math.min(...x));
  const sides = [
    [0, front + 1, -1],
    [front, x.length, 1],
  ];
  const band = sides
    .filter(([from, to]) => to - from > 1)
    .map(([from, to, side]) => {
      const [out, back] = [edge(side), edge(-side)].map((points) => points.slice(from, to));
      return `${run([...out, ...back.reverse()])} Z`;
    });
  const ticks = labels.map((label) => {
    const y = up(Number(label)).toFixed(2);
    return `<g data-tick="y"><line x1="${LEFT}" x2="${right}" y1="${y}" y2="${y}" />
      <text x="${LEFT - 8}" y="${y}">${label.replace("-", MINUS)}</text></g>`;
  });
  return `<g data-chart="${name}">
    <text class="title" x="${LEFT}" y="${top - 9}">${title}</text>${ticks.join("")}
    <path class="band" d="${band.join(" ")}" />
    <path class="cfd" d="${run(place(...cfd))}" />
    <path class="s2" d="${run(place(x, middle))}" />
  </g>`;
}

/**
 * Draws a case's surface (Pressures.surface) in an SVG as wide as the page gives it: Cp around the
 * section, suction upwards; and below it, at a scale of their own, S2's Cp less the CFD's along the
 * upper surface and along the lower, the CFD a line at zero. The faces run from the trailing edge
 * along the lower surface to the leading edge, half of them, and back along the upper one.
 */
export function drawPressure(svg, { x, cfd, s2, half }) {
  svg.setAttribute("height", HEIGHT);
  const right = svg.getBoundingClientRect().width - RIGHT;
  const across = scale(0, 1, LEFT, right);
  const along = rounded(0, 1, 5).map((label) => {
    const at = across(Number(label)).toFixed(2);
    return `<g data-tick="x"><line x1="${at}" x2="${at}" y1="${CP.top}" y2="${BOTTOM}" />
      <text x="${at}" y="${BOTTOM + 18}">${label}</text></g>`;
  });
  const ends = (side) => s2.map((value, k) => value + side * half[k]);
  const [low, high] = extent([cfd, ends(1), ends(-1)], 0.04);
  const whole = plot(CP, {
    across,
    right,
    up: scale(low, high, CP.top, CP.top + CP.height),
    labels: rounded(low, high, 4),
    x,
    middle: s2,
    half,
    cfd: [x, cfd],
  });
  const apart = s2.map((value, k) => value - cfd[k]);
  const edges = (side) => apart.map((value, k) => value + side * half[k]);
  const [least, most] = extent([[0], edges(1), edges(-1)], 0.08);
  const nose = x.length / 2;
  const parts = APART.map((chart, k) => {
    const side = (list) => (k === 0 ? list.slice(nose) : list.slice(0, nose));
    return plot(chart, {
      across,
      right,
      up: scale(least, most, chart.top + chart.height, chart.top),
      labels: rounded(least, most, 3),
      x: side(x),
      middle: side(apart),
      half: side(half),
      cfd: [
        [0, 1],
        [0, 0],
      ],
    });
  });
  svg.innerHTML = `${along.join("")}${whole}${parts.join("")}
    <text class="title" x="${LEFT}" y="${HEIGHT - 4}">Distance along the chord</text>`;
}
