# TeachForge — Train Your Own AI Classifier in Your Browser

Teach a computer your own categories in under a minute. Draw a few examples of each class (or upload images), then watch a few-shot machine-learning model recognise new drawings live — with confidence bars and the nearest neighbours it compared against.

**Live demo:** https://teachforge-dilawars-projects-825d5766.vercel.app/

## Features

- **Teach mode** — up to 4 custom classes (rename them anything: cats vs dogs, happy vs sad faces, your own handwriting…), drawing canvas with adjustable brush, image upload, per-example thumbnails with delete
- **Instant demo** — one click trains the model on 24 generated sample shapes (circle / square / triangle / star)
- **Test mode** — draw or upload something new and get a live prediction as you draw, confidence bars per class, and the k nearest training examples with distances
- **Honest accuracy** — leave-one-out cross-validation report, so you see how well the model really generalises
- **Model export / import** — save your trained model as a JSON file and load it anywhere; auto-saved in localStorage between visits
- **Private by design** — 100% client-side, no API keys, drawings never leave the device

## How it works

Every drawing becomes a 272-number feature fingerprint: a bounding-box-normalised 16×16 ink-density grid (so position and size don't matter), a 12-bin colour histogram, and shape ratios. Classification is distance-weighted k-nearest neighbours (k adjustable 1–9) written from scratch in TypeScript — few-shot learning with zero ML libraries.

Unit tests (`test-lib.mts`, 12/12 passing) verify feature extraction, prediction, cross-validation (100% leave-one-out on sample shapes, 20/20 unseen jittered shapes classified correctly), and model serialisation.

## Tech stack

- Next.js 14 (App Router) + React 18
- TypeScript
- Tailwind CSS
- Canvas API — no backend, no database, no API keys

## Run locally

```bash
npm install
npm run dev
```

Then open http://localhost:3000.

## License

MIT — free to use and learn from.
