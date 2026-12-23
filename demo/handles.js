/**
 * The drawing's handles: dots a reader drags to bend the section, to thicken it and to tilt it.
 * Each moves the sliders it stands for, which hold what it sets to their own ranges; they stay the
 * way to set a design to a figure, and the one from a keyboard.
 */

import { camber, halfThickness, turned } from "./section.js";

/** Where along the chord the thickness is dragged: the 4-digit thickness is greatest near 0.3. */
const STATION = 0.3;
/** Where a label's baseline stands, above its dot or below it, and the room it takes, in pixels. */
const ABOVE = -14;
const BELOW = 24;
const ROOM = 28;

const radians = (degrees) => (degrees * Math.PI) / 180;

/**
 * Where each handle of a design stands in the drawing: over the maximum camber on the upper surface
 * (a 5-digit section, whose mean line is one of five, has none there), at STATION on the lower one
 * and at the trailing edge.
 */
function places(design) {
  const { family, m, p, t, alpha_deg } = design;
  const [line, slope] = camber(design, STATION);
  const theta = Math.atan(slope);
  const half = halfThickness(STATION, t);
  const found = {
    thickness: [STATION + half * Math.sin(theta), line - half * Math.cos(theta)],
    tilt: [1, 0],
  };
  if (family === "4-digit") found.bend = [p, m + halfThickness(p, t)];
  const drawn = Object.entries(found).map(([name, at]) => [name, turned(at, radians(alpha_deg))]);
  return Object.fromEntries(drawn);
}

/** Sets a slider, and returns what it took: the value, held to its range. */
function slide(id, value) {
  const input = document.getElementById(id);
  input.value = String(value);
  return Number(input.value);
}

/** What dragging each handle of a design to a point of the drawing sets. */
const MOVES = {
  bend(point, design) {
    const [x, y] = turned(point, radians(design.alpha_deg));
    const p = slide("p", x);
    slide("m", y - halfThickness(p, design.t));
  },
  thickness(point, design) {
    const [, y] = turned(point, radians(design.alpha_deg));
    const [line, slope] = camber(design, STATION);
    slide("t", (line - y) / (halfThickness(STATION, 1) * Math.cos(Math.atan(slope))));
  },
  // A pointer ahead of the quarter chord, about which the section turns, counts as one as far
  // behind it: else the tilt would flip between its slider's ends as the pointer passes its level.
  tilt([x, y]) {
    slide("alpha", (Math.atan2(y, Math.abs(x - 0.25)) * 180) / Math.PI);
  },
};

/**
 * Puts a design's handles where they stand in the drawing, as large on any screen. A label stands
 * above its dot, the thickness's below it, clear of the section; or on the other side, where the
 * section leaves it no room in the drawing.
 */
export function placeHandles(svg, design) {
  const at = places(design);
  const size = 1 / svg.getScreenCTM().a;
  const { y: top, height } = svg.viewBox.baseVal;
  for (const handle of svg.querySelectorAll("[data-handle]")) {
    const name = handle.dataset.handle;
    handle.toggleAttribute("hidden", !(name in at));
    if (!(name in at)) continue;
    const [x, y] = at[name];
    const above = name === "thickness" ? top + height - y < ROOM * size : y - top >= ROOM * size;
    handle.setAttribute("transform", `translate(${x} ${y}) scale(${size})`);
    handle.querySelector("text").setAttribute("y", above ? ABOVE : BELOW);
  }
}

/**
 * Lets a reader drag the handles: `design` gives the design the sliders hold, and `changed` is
 * called each time a drag has moved them. A pointer takes the nearest handle to it, as their
 * reaches overlap on a thin section, and holds that one: two fingers can drag two.
 */
export function startHandles(svg, design, changed) {
  const held = new Map();
  const pointed = (event) => {
    const point = new DOMPoint(event.clientX, event.clientY);
    const { x, y } = point.matrixTransform(svg.getScreenCTM().inverse());
    return [x, y];
  };
  const onHandle = (event) => event.target.closest("[data-handle]") !== null;
  // Else the page scrolls under a finger that drags a handle: Chrome takes no touch-action from a
  // shape in an SVG.
  const still = (event) => {
    if (onHandle(event)) event.preventDefault();
  };
  svg.addEventListener("touchstart", still, { passive: false });
  svg.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || !onHandle(event)) return;
    event.preventDefault();
    const [x, y] = pointed(event);
    const grips = Object.entries(places(design())).map(([name, at]) => {
      const [dx, dy] = [at[0] - x, at[1] - y];
      return { name, dx, dy, away: Math.hypot(dx, dy) };
    });
    held.set(
      event.pointerId,
      grips.reduce((near, grip) => (grip.away < near.away ? grip : near)),
    );
    svg.setPointerCapture(event.pointerId);
  });
  svg.addEventListener("pointermove", (event) => {
    const grip = held.get(event.pointerId);
    if (!grip) return;
    const shape = design();
    if (!(grip.name in places(shape))) return; // hidden while held: the series was changed
    const [x, y] = pointed(event);
    MOVES[grip.name]([x + grip.dx, y + grip.dy], shape);
    changed();
  });
  // However a drag ends, let go of, cancelled or taken away, its pointer is lost.
  svg.addEventListener("lostpointercapture", (event) => held.delete(event.pointerId));
}
