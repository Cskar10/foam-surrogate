// Drives the demo page (demo/index.html) in headless Chrome for tests/test_demo_page.py, over
// Chrome's DevTools protocol on a pipe (--remote-debugging-pipe), so it needs no port and no
// dependency. Its arguments: Chrome, the page's URL and a folder for Chrome's profile, which the
// caller makes and removes. On stdin comes one JSON object: the designs, a list of { family, m, p,
// t, alpha_deg, reynolds } with their numbers as the text of the file they come from, and the
// training range of each slider, its least and greatest value as text, by the slider's id. First it
// reads what the page shows on opening: how many predictions it says it has made, the outputs
// without a text and the charts drawn. For each design it sets the page's controls as a reader
// would, by their values and the events a slider or a button fires, another of them last each time,
// then reads back the text of every shown element that holds an output ([data-out]), the value and
// the label of each button chosen, each shown slider's range and its marks of the training range,
// the page's text with each output's text replaced by its name (its skeleton), the paragraph under
// the cards as a reader sees it, and the plots, the pressure's and the live curves': the size of
// each drawing, each axis's ticks where they are drawn, each curve's points, each mark's middle and
// whatever in it a reader could not make out. Then, once, the page's text as a reader sees it, the
// paint of the pressure plots' curves and of the key to them, where on the screen a reader meets
// each curve of all the plots, and each slider's shading as Chrome paints it and where its thumb
// stands at each end of the training range. It prints one JSON object: that opening, the readings
// in the designs' order, that text, the paints, the curves met, the shading and every error the
// page reported. It exits 1 on a failure of its own, Chrome's included, and gives Chrome no more
// than REPLY_MS to answer each command.
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";

const REPLY_MS = 90000;
const [chrome, url, profile] = process.argv.slice(2);
const { designs, trained } = JSON.parse(readFileSync(0, "utf8"));
// --no-sandbox: the page is the repository's own, served on the loopback; CI's Ubuntu runners
// restrict the user namespaces Chrome's sandbox needs. --disable-background-networking and
// --disable-component-update: no fetches of Chrome's own in the background, components included.
const browser = spawn(
  chrome,
  [
    "--headless=new",
    "--remote-debugging-pipe",
    "--no-sandbox",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-background-networking",
    "--disable-component-update",
    `--user-data-dir=${profile}`,
    "about:blank",
  ],
  { stdio: ["ignore", "ignore", "pipe", "pipe", "pipe"] },
);
let stderr = "";
browser.stdio[2].on("data", (chunk) => {
  stderr = (stderr + chunk.toString("utf8")).slice(-4000);
});

const waiting = new Map();
const listeners = [];
let failure = null;
let nextId = 0;
let pending = Buffer.alloc(0);

/** Fails every command waiting, and every one sent after, with the first error. */
function fail(error) {
  failure ??= error;
  for (const { reject } of waiting.values()) reject(failure);
  waiting.clear();
}

browser.on("error", (error) => fail(new Error(`Chrome did not start: ${error.message}`)));
// Chrome's end is reported once, with all it wrote to stderr: 'close' comes after its exit and
// the end of its pipes, whose own errors (EPIPE, ECONNRESET) say only that it has gone.
browser.on("close", (code, signal) => {
  fail(new Error(`Chrome exited (${code ?? signal}): ${stderr}`));
});
browser.stdio[3].on("error", () => {});
browser.stdio[4].on("error", () => {});
browser.stdio[4].on("data", (chunk) => {
  pending = Buffer.concat([pending, chunk]);
  for (let end = pending.indexOf(0); end >= 0; end = pending.indexOf(0)) {
    const message = JSON.parse(pending.subarray(0, end).toString("utf8"));
    pending = pending.subarray(end + 1);
    if (message.id !== undefined && waiting.has(message.id)) {
      const { resolve, reject, method } = waiting.get(message.id);
      waiting.delete(message.id);
      if (message.error) reject(new Error(`${method}: ${message.error.message}`));
      else resolve(message.result);
    } else {
      for (const listener of listeners) listener(message);
    }
  }
});

/** One protocol command, to the browser or (with a session) to the page. */
function send(method, params = {}, sessionId = undefined) {
  if (failure) return Promise.reject(failure);
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      waiting.delete(id);
      reject(new Error(`Chrome gave no answer to ${method} in ${REPLY_MS / 1000} s: ${stderr}`));
    }, REPLY_MS);
    const settled = (then) => (value) => {
      clearTimeout(timer);
      then(value);
    };
    waiting.set(id, { resolve: settled(resolve), reject: settled(reject), method });
    browser.stdio[3].write(`${JSON.stringify({ id, method, params, sessionId })}\0`);
  });
}

/**
 * What the page shows before a control is touched (run in the page): its count of predictions, the
 * outputs shown without a text, and the charts with something drawn in them.
 */
function opening() {
  const outputs = [...document.querySelectorAll("[data-out]")];
  const charts = [...document.querySelectorAll("[data-chart]")];
  return {
    total: document.querySelector('[data-out="live-total"]').textContent,
    empty: outputs
      .filter((one) => one.checkVisibility() && one.textContent === "")
      .map((one) => one.dataset.out),
    charts: charts.filter((one) => one.querySelector("path")).map((one) => one.dataset.chart),
  };
}

/**
 * Sets the page's controls to a design, then reads the page back (run in the page). The series is
 * set first and the others after it, in an order that ends on another of them from one `turn` to
 * the next, so that whatever follows only some of the controls is read stale. The series has its
 * turn too: chosen again last, once the control before it was set under the other series.
 */
function drive(design, turn) {
  // What the controls a reader sees give: the buttons chosen and the sliders' values.
  const given = () =>
    [...document.querySelectorAll(".controls input")]
      .filter((input) => input.checkVisibility() && (input.type === "range" || input.checked))
      .map((input) => (input.type === "range" ? Number(input.value) : input.value))
      .join(" ");
  // A control fires `input` as it is moved and `change` once let go of: here, when the next one is
  // moved, and the last only after the page is read, which must have followed it by then.
  let changes = 0;
  let letGo = () => {};
  const move = (input, property, value) => {
    letGo();
    const before = given();
    input[property] = value;
    input.dispatchEvent(new Event("input", { bubbles: true }));
    if (given() !== before) changes += 1;
    letGo = () => input.dispatchEvent(new Event("change", { bubbles: true }));
  };
  const choose = (name, value) =>
    move(document.querySelector(`input[name="${name}"][value="${value}"]`), "checked", true);
  const slide = (id, value) => move(document.getElementById(id), "value", value);
  const four = design.family === "4-digit";
  const [series, other] = four ? ["4-digit", "5-digit"] : ["5-digit", "4-digit"];
  const rest = [
    ...(four
      ? [() => slide("m", design.m), () => slide("p", design.p)]
      : [() => choose("line", design.family.slice(0, 3))]),
    () => slide("t", design.t),
    () => slide("alpha", design.alpha_deg),
    () => slide("re", design.reynolds),
  ];
  const first = turn % (rest.length + 1);
  const moves = [() => choose("family", series), ...rest.slice(first), ...rest.slice(0, first)];
  if (first === rest.length) {
    moves.splice(-1, 0, () => choose("family", other));
    moves.push(() => choose("family", series));
  }
  for (const set of moves) set();
  const out = {};
  for (const element of document.querySelectorAll("[data-out]")) {
    if (element.checkVisibility()) out[element.dataset.out] = element.textContent;
  }
  const labels = {};
  for (const name of ["family", "line"]) {
    const chosen = document.querySelector(`input[name="${name}"]:checked`);
    if (chosen?.checkVisibility()) {
      out[name] = chosen.value;
      labels[name] = chosen.closest("label").textContent.trim();
    }
  }
  const sliders = {};
  for (const input of document.querySelectorAll('input[type="range"]')) {
    if (!input.checkVisibility()) continue;
    const style = getComputedStyle(input);
    sliders[input.id] = {
      min: input.min,
      max: input.max,
      step: input.step,
      from: style.getPropertyValue("--trained-from").trim(),
      to: style.getPropertyValue("--trained-to").trim(),
    };
  }
  const skeleton = document.body.cloneNode(true);
  for (const element of skeleton.querySelectorAll("[data-out]")) {
    element.textContent = `{${element.dataset.out}}`;
  }
  // A plot's tick labels are numbers of the case drawn, read with the plots below.
  for (const element of skeleton.querySelectorAll("script, style, [data-tick]")) element.remove();
  // The paragraph under the cards as a reader sees it, its hidden parts left out, d as {d}; null
  // where the paragraph itself is not shown (innerText would then give its hidden text too).
  const paragraph = document.querySelector("p.distance");
  let explained = null;
  if (paragraph?.checkVisibility()) {
    const d = paragraph.querySelector('[data-out="d"]');
    const value = d?.textContent;
    if (d) d.textContent = "{d}";
    explained = paragraph.innerText.replace(/\s+/g, " ").trim();
    if (d) d.textContent = value;
  }
  // A drawing of plots, null where it is not shown: its size, its titles, the ticks of the axis its
  // charts share, each chart's titles, ticks, curves and marks (a dot, a line that is no tick's),
  // with their paint, and what a reader could not make out.
  const drawn = (drawing) => {
    if (!drawing?.checkVisibility()) return null;
    const { left, right, top, bottom, width, height } = drawing.getBoundingClientRect();
    const all = (root, selector) => [...root.querySelectorAll(selector)];
    const card = getComputedStyle(drawing.closest("section")).backgroundColor;
    const boxes = all(drawing, "path").map((path) => path.getBoundingClientRect());
    // What a reader could not make out: whatever is hidden or clear, does not lie whole within the
    // drawing (to a pixel) or has the colour of the card behind it, and any text across a curve.
    const unread = all(drawing, "text, line, path, circle").filter((element) => {
      const box = element.getBoundingClientRect();
      const { fill, stroke } = getComputedStyle(element);
      const text = element.tagName === "text";
      const haloed = text || element.tagName === "circle"; // its stroke, in the card's colour
      const across = (curve) =>
        box.left < curve.right &&
        box.right > curve.left &&
        box.top < curve.bottom &&
        box.bottom > curve.top;
      return (
        !element.checkVisibility({ opacityProperty: true, visibilityProperty: true }) ||
        Math.min(box.left - left, right - box.right, box.top - top, bottom - box.bottom) < -1 ||
        (haloed ? [fill] : [fill, stroke]).includes(card) ||
        (text && boxes.some(across))
      );
    });
    // Each tick of an axis: its label, and where the middles of its line and of its label are drawn
    // along the axis, in pixels from the drawing's own corner.
    const ticks = (root, axis) => {
      const middle = (element) => {
        const box = element.getBoundingClientRect();
        return axis === "x" ? (box.left + box.right) / 2 - left : (box.top + box.bottom) / 2 - top;
      };
      const lines = all(root, `[data-tick="${axis}"] line`);
      const labels = all(root, `[data-tick="${axis}"] text`);
      return labels.map((text, k) => [text.textContent, middle(lines[k]), middle(text)]);
    };
    const titles = (root) => all(root, ":scope > .title").map((title) => title.textContent);
    const charts = {};
    for (const chart of drawing.querySelectorAll("[data-chart]")) {
      charts[chart.dataset.chart] = {
        titles: titles(chart),
        ticks: ticks(chart, "y"),
        // Each curve's name and its points, in the order they are painted, each over the last.
        curves: all(chart, "path").map((path) =>
          ["class", "d"].map((attribute) => path.getAttribute(attribute)),
        ),
        // Each mark's name, its middle, in pixels from the drawing's own corner, as painted, and
        // its height.
        marks: all(chart, ":scope > line, :scope > circle").map((mark) => {
          const box = mark.getBoundingClientRect();
          const [x, y] = [(box.left + box.right) / 2 - left, (box.top + box.bottom) / 2 - top];
          return [mark.getAttribute("class"), x, y, box.height];
        }),
        paints: all(chart, ":scope > path, :scope > line, :scope > circle").map((one) => {
          const { stroke, strokeWidth, strokeOpacity, strokeDasharray, fill, fillOpacity } =
            getComputedStyle(one);
          const paint = { stroke, strokeWidth, strokeOpacity, strokeDasharray, fill, fillOpacity };
          return [one.getAttribute("class"), paint];
        }),
      };
    }
    return {
      ...{ width, height, titles: titles(drawing), ticks: ticks(drawing, "x"), charts },
      unread: unread.map((one) => one.textContent || one.getAttribute("class") || one.tagName),
    };
  };
  const reading = {
    changes,
    out,
    labels,
    sliders,
    skeleton: skeleton.textContent.replace(/\s+/g, " ").trim(),
    explained,
    plots: drawn(document.querySelector("svg.plots")),
    curves: ["Cl", "Cd"].map((q) => {
      const figure = document.querySelector(`.curve[data-quantity="${q}"]`);
      const title = figure.querySelector("h3").innerText;
      return { title, drawing: drawn(figure.querySelector("svg")) };
    }),
  };
  letGo();
  return reading;
}

/**
 * The page's text as a reader sees it, its hidden elements left out and each output's text
 * replaced by {its name} (run in the page).
 */
function seen() {
  const outputs = [...document.querySelectorAll("[data-out]")];
  const values = outputs.map((element) => element.textContent);
  for (const element of outputs) element.textContent = `{${element.dataset.out}}`;
  const text = document.body.innerText.replace(/\s+/g, " ").trim();
  outputs.forEach((element, k) => {
    element.textContent = values[k];
  });
  return text;
}

/**
 * How the pressure plots' curves are painted, and the caption's key to them (run in the page): each
 * curve by its chart and its name, and each of the key's samples that shows by its name, with the
 * words a reader sees after it.
 */
function paints() {
  const paint = (element) => {
    const { stroke, strokeWidth, strokeOpacity, fill, fillOpacity, fillRule } =
      getComputedStyle(element);
    return { stroke, strokeWidth, strokeOpacity, fill, fillOpacity, fillRule };
  };
  const curves = {};
  for (const path of document.querySelectorAll("svg.plots [data-chart] path")) {
    const chart = path.closest("[data-chart]").dataset.chart;
    curves[`${chart} ${path.getAttribute("class")}`] = paint(path);
  }
  const key = {};
  for (const sample of document.querySelectorAll(".pressure .key")) {
    const drawn = sample.querySelector("[class]");
    if (!drawn.checkVisibility({ opacityProperty: true, visibilityProperty: true })) continue;
    const words = sample.innerText.replace(/\s+/g, " ").trim();
    key[drawn.getAttribute("class")] = { ...paint(drawn), words };
  }
  return { curves, key };
}

/**
 * Where on the screen a reader meets the curves of a drawing (run in the page). For each of its
 * charts, by the curves' names: whether each line is met halfway between each two neighbouring
 * points of its own, and whether the band is, halfway between each two of the lines it is `about`,
 * in their order. A curve is met at a point of the drawing where it is among the elements there
 * with none above it but the chart's other curves and its marks; so one moved, cut off, covered or
 * not filled there is not.
 */
function met(drawing, about) {
  // What a pointer passes through covers a curve all the same.
  const style = document.head.appendChild(document.createElement("style"));
  style.textContent = "* { pointer-events: auto !important; }";
  drawing.scrollIntoView({ block: "center" });
  const { left, top } = drawing.getBoundingClientRect();
  const found = {};
  for (const chart of drawing.querySelectorAll("[data-chart]")) {
    const parts = [...chart.querySelectorAll(":scope > path, :scope > line, :scope > circle")];
    const curves = parts.filter((part) => part.tagName === "path");
    const byName = new Map(curves.map((path) => [path.getAttribute("class"), path]));
    // Chrome meets a dashed line on its dashes alone, so each is read here as if it were solid.
    for (const path of curves) path.style.strokeDasharray = "none";
    const along = (path) =>
      path
        .getAttribute("d")
        .split("M ")
        .slice(1)
        .flatMap((run) => {
          const places = run.match(/-?[\d.]+ -?[\d.]+/g).map((at) => at.split(" ").map(Number));
          const halfway = ([x, y], k) => [(x + places[k][0]) / 2, (y + places[k][1]) / 2];
          return places.slice(1).map(halfway);
        });
    const meets = (path, points) =>
      points.map(([x, y]) => {
        const there = document.elementsFromPoint(left + x, top + y);
        const at = there.indexOf(path);
        return at >= 0 && there.slice(0, at).every((element) => parts.includes(element));
      });
    const here = {};
    for (const [name, path] of byName) if (name !== "band") here[name] = meets(path, along(path));
    const lines = about.filter((name) => byName.has(name)).map((name) => byName.get(name));
    here.band = meets(byName.get("band"), lines.flatMap(along));
    for (const path of curves) path.style.strokeDasharray = "";
    found[chart.dataset.chart] = here;
  }
  style.remove();
  return found;
}

/** Shows a 4-digit section's controls, as a reader would choose them (run in the page). */
function fourDigit() {
  const input = document.querySelector('input[name="family"][value="4-digit"]');
  input.checked = true;
  input.dispatchEvent(new Event("input", { bubbles: true }));
}

/** Sets one slider to a value, as a reader would (run in the page). */
function slideTo(id, value) {
  const input = document.getElementById(id);
  input.value = value;
  input.dispatchEvent(new Event("input", { bubbles: true }));
}

/** A protocol node and every node under it, its shadow trees' included. */
function* nodes(node) {
  yield node;
  for (const child of [...(node.shadowRoots ?? []), ...(node.children ?? [])]) yield* nodes(child);
}

/** A protocol node's attributes, by name. */
function attributes(node) {
  const found = {};
  const list = node.attributes ?? [];
  for (let k = 0; k < list.length; k += 2) found[list[k]] = list[k + 1];
  return found;
}

/**
 * Each slider's shading as Chrome paints it and its thumb as Chrome lays it out: the computed
 * background of the slider's track, the track's width, and the thumb's centre in pixels from the
 * track's left end with the slider set to each end of its training range. The track and the
 * thumb are nodes of the slider's own shadow tree, which the page's script cannot reach.
 */
async function shading(page, evaluate) {
  await evaluate(`(${fourDigit})()`);
  await page("DOM.enable");
  await page("CSS.enable");
  const { root } = await page("DOM.getDocument", { depth: -1, pierce: true });
  const found = {};
  for (const input of nodes(root)) {
    const { id, type } = attributes(input);
    if (input.nodeName !== "INPUT" || type !== "range") continue;
    const parts = {};
    for (const shadow of input.shadowRoots ?? []) {
      for (const node of nodes(shadow)) parts[attributes(node).id] = node.nodeId;
    }
    if (parts.track === undefined || parts.thumb === undefined) {
      throw new Error(`slider ${id}: no track or thumb in its shadow tree`);
    }
    const { computedStyle } = await page("CSS.getComputedStyleForNode", { nodeId: parts.track });
    const reading = {
      background: computedStyle.find(({ name }) => name === "background-image").value,
    };
    for (const [end, value] of [
      ["low", trained[id][0]],
      ["high", trained[id][1]],
    ]) {
      await evaluate(`(${slideTo})(${JSON.stringify(id)}, ${JSON.stringify(value)})`);
      const track = (await page("DOM.getBoxModel", { nodeId: parts.track })).model.padding;
      const thumb = (await page("DOM.getBoxModel", { nodeId: parts.thumb })).model.border;
      reading.width = track[2] - track[0];
      reading[end] = (thumb[0] + thumb[2]) / 2 - track[0];
    }
    found[id] = reading;
  }
  return found;
}

async function main() {
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  const page = (method, params = {}) => send(method, params, sessionId);
  const errors = [];
  const reported = ["error", "warning"];
  listeners.push((message) => {
    if (message.sessionId !== sessionId) return;
    const { method, params } = message;
    if (method === "Runtime.exceptionThrown") {
      const details = params.exceptionDetails;
      errors.push(`exception: ${details.exception?.description ?? details.text}`);
    } else if (method === "Runtime.consoleAPICalled" && reported.includes(params.type)) {
      const text = params.args.map((arg) => arg.value ?? arg.description).join(" ");
      errors.push(`console.${params.type}: ${text}`);
    } else if (method === "Log.entryAdded" && params.entry.level === "error") {
      errors.push(`log: ${params.entry.text} ${params.entry.url ?? ""}`.trim());
    }
  });
  const evaluate = async (expression) => {
    const { result, exceptionDetails } = await page("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (exceptionDetails) {
      throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    }
    return result.value;
  };
  await page("Runtime.enable");
  await page("Log.enable");
  await page("Page.enable");
  // A window the whole of the plots' drawing fits in.
  const window = { width: 1200, height: 900, deviceScaleFactor: 1, mobile: false };
  await page("Emulation.setDeviceMetricsOverride", window);
  const { errorText } = await page("Page.navigate", { url });
  if (errorText) throw new Error(`the page did not load: ${errorText}`);
  // The page marks its root once it has built the model and shown its first design. Just after
  // the navigation commits, the new document may have no root yet.
  const state = await evaluate(`new Promise((resolve) => {
    const started = Date.now();
    const wait = () => {
      const state = document.documentElement?.dataset.state;
      if (state) resolve(state);
      else if (Date.now() - started > 60000) resolve("timed out");
      else setTimeout(wait, 10);
    };
    wait();
  })`);
  if (state !== "ready") {
    const shown = await evaluate("document.body?.innerText ?? ''");
    throw new Error(`the page is not ready (${state}): ${shown.slice(0, 500)} ${errors}`);
  }
  const opened = await evaluate(`(${opening})()`);
  const readings = [];
  for (const [turn, design] of designs.entries()) {
    readings.push(await evaluate(`(${drive})(${JSON.stringify(design)}, ${turn})`));
  }
  const visible = await evaluate(`(${seen})()`);
  const painted = await evaluate(`(${paints})()`);
  const curves = {};
  for (const [drawing, about] of [
    ["svg.plots", ["s2"]],
    ['.curve[data-quantity="Cl"] svg', ["trusted", "possible"]],
    ['.curve[data-quantity="Cd"] svg', ["trusted", "possible"]],
  ]) {
    const found = `document.querySelector(${JSON.stringify(drawing)})`;
    Object.assign(curves, await evaluate(`(${met})(${found}, ${JSON.stringify(about)})`));
  }
  const shaded = await shading(page, evaluate);
  const once = { opened, visible, painted, met: curves, shading: shaded };
  process.stdout.write(JSON.stringify({ readings, ...once, errors }));
}

try {
  await main();
} catch (error) {
  process.stderr.write(`${error.stack ?? error}\n`);
  process.exitCode = 1;
} finally {
  if (browser.pid !== undefined && browser.exitCode === null && browser.signalCode === null) {
    const exited = new Promise((resolve) => browser.once("exit", resolve));
    // Closed through the protocol, Chrome removes the folders it keeps beside the profile, in the
    // temporary folder; killed, it leaves them there.
    if (failure) browser.kill();
    else send("Browser.close").catch(() => {});
    const late = setTimeout(() => browser.kill("SIGKILL"), 5000);
    await exited;
    clearTimeout(late);
  }
}
