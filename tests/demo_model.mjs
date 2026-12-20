// Predicts designs with demo/model.js, built as the page builds it, for tests/test_demo_model.py:
// the model's data file is the first argument, the designs come on stdin as a JSON list, and their
// predictions go to stdout as a JSON list in the same order.
import { readFileSync } from "node:fs";
import { S0Thin } from "../demo/model.js";

const model = new S0Thin(JSON.parse(readFileSync(process.argv[2], "utf8")));
const designs = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(designs.map((design) => model.predict(design))));
