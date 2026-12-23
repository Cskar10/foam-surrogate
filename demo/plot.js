/** What the page's plots share: the page's minus sign, for their labels, and an axis's scale. */

export const MINUS = "\u2212";

/** The scale that takes low to `from` and high to `to`, in pixels. */
export function scale(low, high, from, to) {
  return (value) => from + ((value - low) / (high - low)) * (to - from);
}
