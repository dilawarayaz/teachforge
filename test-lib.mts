import { extractFeatures, predict, looAccuracy, syntheticShape, serializeModel, parseModel, FEATURE_LEN, type Example } from "./lib/teach.ts";

let pass = 0, fail = 0;
const check = (name: string, cond: boolean) => { cond ? pass++ : fail++; console.log(cond ? "PASS" : "FAIL", name); };

const shapes = ["circle", "square", "triangle", "star"] as const;
const examples: Example[] = [];
shapes.forEach((shape, ci) => {
  for (let i = 0; i < 8; i++) {
    const s = syntheticShape(shape, 64, 0.35, ci * 100 + i * 7 + 3);
    examples.push({ id: `${shape}-${i}`, classId: shape, features: extractFeatures(s.data, s.width, s.height) });
  }
});
check("feature length", examples[0].features.length === FEATURE_LEN);
check("features finite", examples.every(e => e.features.every(v => isFinite(v) && v >= 0)));

// unseen jittered shapes should classify correctly
let correct = 0;
shapes.forEach((shape, ci) => {
  for (let i = 0; i < 5; i++) {
    const s = syntheticShape(shape, 64, 0.3, 999 + ci * 50 + i * 13);
    const p = predict(extractFeatures(s.data, s.width, s.height), examples, 5);
    if (p && p.classId === shape) correct++;
  }
});
console.log("unseen accuracy", correct, "/20");
check("unseen shapes >= 80% correct", correct >= 16);

const acc = looAccuracy(examples, 3);
console.log("LOO accuracy", acc);
check("LOO accuracy computed and > 0.7", acc !== null && acc > 0.7);

const p = predict(examples[0].features, examples, 5);
check("prediction confidence in (0,1]", !!p && p.confidence > 0 && p.confidence <= 1);
check("scores sum to 1", !!p && Math.abs(Object.values(p.scores).reduce((a, b) => a + b, 0) - 1) < 1e-9);
check("neighbours sorted by distance", !!p && p.neighbours.every((n, i, a) => i === 0 || a[i - 1].distance <= n.distance));
check("empty examples -> null", predict(examples[0].features, []) === null);
check("loo small -> null", looAccuracy(examples.slice(0, 2)) === null);

const classes = shapes.map(s => ({ id: s, name: s, color: "#fff" }));
const round = parseModel(serializeModel(classes, examples));
check("model round-trip", !!round && round.examples.length === examples.length && round.classes.length === 4);
check("bad model rejected", parseModel("not json") === null && parseModel('{"classes":[]}') === null);

// blank canvas features are near zero ink
const blank = new Uint8ClampedArray(64 * 64 * 4).fill(255);
const bf = extractFeatures(blank, 64, 64);
check("blank image low ink", bf.slice(0, 256).every(v => v === 0));

console.log(`\n${pass} passed, ${fail} failed`);
if (fail) process.exit(1);
