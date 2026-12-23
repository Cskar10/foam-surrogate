/**
 * The demo page: S0-thin on sliders (studies/demo/README.md). It loads the export's two files,
 * rebuilds S0-thin from them (model.js), and on every change of a control, or drag of a dot of the
 * drawing (handles.js), shows S0-thin's prediction of the design the controls give and of its
 * section at every angle of attack (curves.js); then S2's pressure at the nearest of its cases,
 * once their data have come.
 */

import { drawCurve, sweep } from "./curves.js";
import { placeHandles, startHandles } from "./handles.js";
import { euclidean, inputs, records, S0Thin } from "./model.js";
import { MINUS } from "./plot.js";
import { drawPressure, Pressures } from "./pressure.js";
import { outline, turned } from "./section.js";

/** The quantities the page shows; it does not work out the moment, S0-thin's third. */
const QUANTITIES = ["Cl", "Cd"];
/** The band's half width in spreads: S +- 1.96 sigma (judge.COVERAGE_WIDTH). */
const BAND = 1.96;
/**
 * The decimals each kind of number is shown to, and the factor from the model's value to the one
 * shown: a share in per cent, a Reynolds number in millions.
 */
const FIGURES = {
  m: [2, 100],
  p: [3, 1],
  t: [2, 100],
  alpha: [2, 1],
  re: [2, 1e-6],
  Cl: [4, 1],
  Cd: [6, 1],
  ld: [1, 1],
  d: [3, 1],
};

/** A number to so many decimals, with the page's minus sign and none on a zero. */
function fixed(value, decimals) {
  const text = value.toFixed(decimals);
  return (Number(text) === 0 ? text.replace("-", "") : text).replace("-", MINUS);
}

/** A number as the page shows numbers of its kind (FIGURES). */
function shown(kind, value) {
  const [decimals, factor] = FIGURES[kind];
  return fixed(value * factor, decimals);
}

/**
 * A ratio to a threshold, to 3 decimals, or as many more as it takes for the figure shown to
 * order against 1 as the ratio does: a gate flags at a score above 1, and 1.0004 is not "1.000".
 */
function againstOne(value) {
  for (let decimals = 3; decimals < 17; decimals++) {
    const text = fixed(value, decimals);
    if (Math.sign(Number(text) - 1) === Math.sign(value - 1)) return text;
  }
  return fixed(value, 17);
}

/**
 * An uncertainty to two significant figures, without an exponent: shown to its coefficient's
 * decimals, the smallest U_num of all (6.8e-7 in lift) would read as zero.
 */
function significant(value) {
  if (value === 0) return "0";
  return fixed(value, Math.max(0, 1 - Math.floor(Math.log10(Math.abs(value)))));
}

const outputs = Object.fromEntries(
  [...document.querySelectorAll("[data-out]")].map((element) => [element.dataset.out, element]),
);

function put(key, text) {
  outputs[key].textContent = text;
}

/** The value of the radio button chosen in a group. */
function chosen(name) {
  return document.querySelector(`input[name="${name}"]:checked`).value;
}

function slider(id) {
  return Number(document.getElementById(id).value);
}

/** The keys that step a slider, and by how many hundredths of its range. */
const KEYS = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 10, PageDown: -10 };

/**
 * Steps a slider from the keyboard as Chrome does of itself: Firefox steps by 1 a slider that takes
 * any value, the camber's from one end to the other.
 */
function step(event) {
  const { target: input, key } = event;
  const held = event.altKey || event.ctrlKey || event.metaKey; // a shortcut of the browser's own
  if (input.type !== "range" || !KEYS[key] || held) return;
  event.preventDefault();
  input.value = Number(input.value) + (KEYS[key] * (input.max - input.min)) / 100;
  input.dispatchEvent(new Event("input", { bubbles: true }));
}

/** Each slider's id, also the kind of number it shows (FIGURES), and the export's column of it. */
const SLIDERS = [
  ["m", "m"],
  ["p", "p"],
  ["t", "t"],
  ["alpha", "alpha_deg"],
  ["re", "reynolds"],
];

/** What a slider's readout adds when its value lies outside the training cases' range. */
const BEYOND = "this value lies outside it";

/**
 * Marks on each slider the range of the training cases, from their least value to their
 * greatest (showControls shows both). The shaded stretch of its track runs between the two as
 * shares of the slider's range (the stylesheet lays them along the thumb's travel).
 */
function markTraining(train) {
  for (const [id, column] of SLIDERS) {
    const values = train.map((row) => row[column]);
    const low = Math.min(...values);
    const high = Math.max(...values);
    const input = document.getElementById(id);
    const min = Number(input.min);
    const span = Number(input.max) - min;
    input.style.setProperty("--trained-from", String((low - min) / span));
    input.style.setProperty("--trained-to", String((high - min) / span));
    input.dataset.low = low;
    input.dataset.high = high;
  }
}

/**
 * A slider's value and its training range's ends as the page shows them, each to its kind's
 * decimals (FIGURES); where the value lies past an end and the two would read the same, both to
 * as many more as it takes to read apart: a camber of 0 beside a least value of 0.0026% reads
 * 0.000% against 0.003%, not 0.00% against 0.00%.
 */
function readouts(id, value, low, high) {
  const [decimals, factor] = FIGURES[id];
  const past = value < low ? "lo" : value > high ? "hi" : null;
  const end = past === "lo" ? low : high;
  let places = decimals;
  while (past && places < 17 && fixed(value * factor, places) === fixed(end * factor, places)) {
    places += 1;
  }
  const at = (key) => (past === key ? places : decimals);
  return {
    value: fixed(value * factor, places),
    lo: fixed(low * factor, at("lo")),
    hi: fixed(high * factor, at("hi")),
  };
}

/**
 * Shows each slider's value and its training range's ends, and says so where the value lies
 * outside that range.
 */
function showControls() {
  const family = chosen("family");
  for (const element of document.querySelectorAll("[data-family]")) {
    element.hidden = element.dataset.family !== family;
  }
  for (const [id] of SLIDERS) {
    const input = document.getElementById(id);
    const value = Number(input.value);
    const low = Number(input.dataset.low);
    const high = Number(input.dataset.high);
    const texts = readouts(id, value, low, high);
    put(id, texts.value);
    put(`${id}-lo`, texts.lo);
    put(`${id}-hi`, texts.hi);
    const outside = value < low || value > high;
    const slider = input.closest(".slider");
    slider.classList.toggle("outside", outside);
    slider.querySelector(".beyond").hidden = !outside;
    put(`${id}-beyond`, outside ? BEYOND : "");
  }
}

/** The design the controls give, as model.js takes it. */
function design() {
  const common = { t: slider("t"), alpha_deg: slider("alpha"), reynolds: slider("re") };
  if (chosen("family") === "4-digit") {
    return { family: "4-digit", m: slider("m"), p: slider("p"), ...common };
  }
  return { family: `${chosen("line")}xx`, m: null, p: null, ...common };
}

let model;
let coverage;
let verified;
/** S2's pressure and the verified cases it was kept for, once their data have come. */
let pressures;
let pressed = null;

/**
 * The case nearest a design's scaled inputs among some verified cases, by the Euclidean distance
 * in S0-thin's inputs scaled by the training cases' extremes (the space of d), the first of them
 * on a tie; with that distance.
 */
function nearest(x, among) {
  let best = 0;
  let distance = Infinity;
  for (let k = 0; k < among.length; k++) {
    const apart = euclidean(x, among[k].x);
    if (apart < distance) {
      best = k;
      distance = apart;
    }
  }
  return { found: among[best].row, distance };
}

/** Shows or hides each element a selector finds. */
function reveal(selector, visible) {
  for (const element of document.querySelectorAll(selector)) element.hidden = !visible;
}

/**
 * Shows a verified case in the outputs a prefix names: its name, set and design, whether the stop
 * rule flagged it, and why, and its distance from the design the controls give.
 */
function showCase(prefix, { found, distance }) {
  put(`${prefix}-name`, found.name);
  put(`${prefix}-set`, found.set);
  put(`${prefix}-family`, found.family);
  const fourDigit = found.family === "4-digit";
  reveal(`.${prefix}-four-digit`, fourDigit);
  put(`${prefix}-m`, fourDigit ? shown("m", found.m) : "");
  put(`${prefix}-p`, fourDigit ? shown("p", found.p) : "");
  put(`${prefix}-t`, shown("t", found.t));
  put(`${prefix}-alpha`, shown("alpha", found.alpha_deg));
  put(`${prefix}-re`, shown("re", found.reynolds));
  put(`${prefix}-flag`, found.flagged ? "flagged" : "not flagged");
  put(`${prefix}-reason`, found.flagged ? found.flag_reason : "");
  reveal(`.${prefix}-reason`, found.flagged);
  put(`${prefix}-distance`, shown("d", distance));
}

/** Shows the verified case nearest scaled inputs, its lift and drag from the CFD, and its cost. */
function showNearest(x) {
  const near = nearest(x, verified);
  const { found } = near;
  showCase("near", near);
  put("near-minutes", String(Math.round(found.core_seconds / 60)));
  for (const q of QUANTITIES) {
    const uncertainty = found[`${q}_u_num`];
    put(`near-${q}`, shown(q, found[`${q}_fine`]));
    put(`near-${q}-unum`, uncertainty === null ? "" : significant(uncertainty));
    reveal(`.u-num[data-quantity="${q}"]`, uncertainty !== null);
    reveal(`.no-u-num[data-quantity="${q}"]`, uncertainty === null);
  }
}

/** Shows S2's pressure against the CFD's at the nearest of the cases it was kept for. */
function showPressure(x) {
  const near = nearest(x, pressed);
  showCase("cp", near);
  const surface = pressures.surface(near.found.name, BAND);
  const { cfd, s2, half } = surface;
  put("cp-held", String(cfd.filter((value, k) => Math.abs(value - s2[k]) <= half[k]).length));
  put("cp-faces", String(cfd.length));
  drawPressure(document.querySelector(".plots"), surface);
}

/**
 * Where the band's coverage shown for a design's family was counted, and when: for a 4-digit
 * section the test set's and for the 230 line the 230xx set's, from S0-thin's predictions of the
 * judged sets after the fact; for the camber study's lines, as that study reports it beside its
 * answer. Each with its counts by quantity.
 */
function coverageOf(family) {
  const { after_the_fact: after, camber_study: lines } = coverage;
  if (family === "4-digit") {
    return { where: "the test set", when: "predicted after the fact", held: after.test };
  }
  if (family === "230xx") {
    return { where: "the 230xx set", when: "predicted after the fact", held: after["230xx"] };
  }
  const line = family.slice(0, 3);
  return {
    where: `the camber study's ${family} cases`,
    when: "reported beside its answer",
    held: lines[line],
  };
}

function path(points, closed) {
  const steps = points.map(([x, y], k) => `${k ? "L" : "M"} ${x.toFixed(5)} ${y.toFixed(5)}`);
  return `${steps.join(" ")}${closed ? " Z" : ""}`;
}

/** The section's drawing. */
const drawing = document.querySelector(".drawing svg");

/** Draws the design's section, its mean line, its chord and its handles, at its angle of attack. */
function draw(shape) {
  const alpha = (shape.alpha_deg * Math.PI) / 180;
  const { upper, lower, line } = outline(shape);
  const around = [...upper.slice().reverse(), ...lower.slice(1)];
  const outlined = path(around.map((p) => turned(p, alpha)), true);
  drawing.querySelector(".outline").setAttribute("d", outlined);
  drawing.querySelector(".mean-line").setAttribute("d", path(line.map((p) => turned(p, alpha))));
  const chord = drawing.querySelector(".chord");
  const [lead, trail] = [turned([0, 0], alpha), turned([1, 0], alpha)];
  for (const [name, value] of [
    ["x1", lead[0]],
    ["y1", lead[1]],
    ["x2", trail[0]],
    ["y2", trail[1]],
  ]) {
    chord.setAttribute(name, value.toFixed(5));
  }
  placeHandles(drawing, shape);
}

/** How many predictions S0-thin has made since the page was opened. */
let live = 0;

/**
 * S0-thin's prediction of a design, and of its section at every angle of the curves; shows how many
 * these are and the time they took, and how many the page has made in all.
 */
function predict(shape) {
  const started = performance.now();
  const prediction = model.predict(shape, QUANTITIES);
  const curve = sweep(model, shape, QUANTITIES);
  const took = performance.now() - started;
  live += 1 + curve.length;
  put("live-count", String(1 + curve.length));
  put("live-took", took < 1 ? "under 1 ms" : `${took.toFixed(0)} ms`);
  put("live-total", live.toLocaleString("en-US"));
  put("live-angles", String(curve.length));
  return { prediction, curve };
}

/** The design the page shows, with S0-thin's predictions of it (predict). */
let current;

/** Predicts the design the controls give, and shows it, unless it is the one shown. */
function update() {
  const shape = design();
  if (current && Object.keys(shape).every((key) => shape[key] === current.shape[key])) return;
  current = { shape, ...predict(shape) };
  show();
}

/** Shows the current design, its predictions and the cases nearest it, at the page's width. */
function show() {
  const { shape, prediction, curve } = current;
  showControls();
  draw(shape);
  const now = { alpha: shape.alpha_deg, ...prediction };
  const band = coverageOf(shape.family);
  for (const q of QUANTITIES) {
    drawCurve(document.querySelector(`.curve[data-quantity="${q}"] svg`), q, curve, now, BAND);
    put(q, shown(q, prediction[q].mean));
    put(`${q}-band`, shown(q, BAND * prediction[q].sigma));
    put(`${q}-held`, String(band.held[q].count));
    put(`${q}-cases`, String(band.held[q].cases));
    put(`${q}-where`, band.where);
    put(`${q}-when`, band.when);
    const gate = prediction.gate[q];
    put(`${q}-flag`, gate.flagged ? "possible result" : "trusted result");
    put(`${q}-sigma-ratio`, againstOne(gate.sigma));
    put(`${q}-d-ratio`, againstOne(gate.d));
    put(`${q}-g`, againstOne(gate.score));
    put(`${q}-signal`, gate.sigma >= gate.d ? "σ" : "d");
    document.querySelector(`.quantity[data-quantity="${q}"]`).classList.toggle(
      "flagged",
      gate.flagged,
    );
  }
  put("ld", shown("ld", prediction.liftToDrag));
  put("d", shown("d", prediction.d));
  const x = model.scaled(inputs(shape));
  showNearest(x);
  if (pressed) showPressure(x);
}

async function load(path, as = "json") {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status} ${response.statusText}`);
  return response[as]();
}

async function start() {
  const [data, cases] = await Promise.all([load("data/s0-thin.json"), load("data/cases.json")]);
  model = new S0Thin(data);
  coverage = data.coverage;
  verified = records(cases).map((row) => ({ row, x: model.scaled(inputs(row)) }));
  const train = records(data.train);
  put("train-count", String(train.length));
  put("case-count", String(verified.length));
  markTraining(train);
  const controls = document.querySelector(".controls");
  controls.addEventListener("input", update);
  controls.addEventListener("change", update); // for a browser that fires it alone
  controls.addEventListener("keydown", step);
  startHandles(drawing, design, update);
  window.addEventListener("resize", show); // the plots are drawn to the page's width
  update();
  reveal(".meter", true);
  document.querySelector(".status").hidden = true;
}

/** Loads the pressure panel's data once the sliders work: they do not wait for its megabytes. */
async function startPressure() {
  reveal(".pressure-status", true);
  const index = await load("data/pressure.json");
  pressures = await Pressures.of(index, await load(`data/${index.file}`, "arrayBuffer"));
  pressed = verified.filter(({ row }) => index.cases.includes(row.name));
  put("cp-count", String(pressed.length));
  reveal(".pressure", true);
  show();
  reveal(".pressure-status", false);
}

/** Runs a part of the start; where it fails, its status line says what did not work, and why. */
async function attempt(part, status, failed) {
  try {
    await part();
  } catch (error) {
    document.querySelector(status).textContent = `${failed}: ${error.message}`;
    document.documentElement.dataset.state = "error";
    throw error;
  }
}

await attempt(start, ".status", "The page could not start");
await attempt(startPressure, ".pressure-status", "The pressure could not be shown");
document.documentElement.dataset.state = "ready";
