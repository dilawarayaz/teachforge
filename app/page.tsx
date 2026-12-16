"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ClassDef, Example, Prediction, extractFeatures, looAccuracy, parseModel,
  predict, serializeModel, syntheticShape,
} from "../lib/teach";

const COLORS = ["#38bdf8", "#f472b6", "#a3e635", "#fbbf24"];
const uid = () => Math.random().toString(36).slice(2, 10);
const SHAPES = ["circle", "square", "triangle", "star"] as const;

const DEFAULT_CLASSES: ClassDef[] = [
  { id: "c1", name: "Circle", color: COLORS[0] },
  { id: "c2", name: "Square", color: COLORS[1] },
  { id: "c3", name: "Triangle", color: COLORS[2] },
];

export default function Home() {
  const [classes, setClasses] = useState<ClassDef[]>(DEFAULT_CLASSES);
  const [examples, setExamples] = useState<Example[]>([]);
  const [selected, setSelected] = useState("c1");
  const [mode, setMode] = useState<"teach" | "test">("teach");
  const [brush, setBrush] = useState(10);
  const [k, setK] = useState(5);
  const [live, setLive] = useState(true);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [hasDrawing, setHasDrawing] = useState(false);
  const [msg, setMsg] = useState("");
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false);
  const last = useRef<{ x: number; y: number } | null>(null);

  const flash = (m: string) => { setMsg(m); setTimeout(() => setMsg(""), 3500); };

  // restore saved model
  useEffect(() => {
    try {
      const raw = localStorage.getItem("teachforge-model");
      if (raw) {
        const m = parseModel(raw);
        if (m && m.examples.length) { setClasses(m.classes); setExamples(m.examples); setSelected(m.classes[0].id); }
      }
    } catch {}
    clearCanvas();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    try {
      if (examples.length) localStorage.setItem("teachforge-model", serializeModel(classes, examples));
    } catch {}
  }, [classes, examples]);

  const clearCanvas = () => {
    const c = canvasRef.current; if (!c) return;
    const ctx = c.getContext("2d")!;
    ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, c.width, c.height);
    setHasDrawing(false); setPrediction(null);
  };

  const canvasFeatures = useCallback(() => {
    const c = canvasRef.current; if (!c) return null;
    const ctx = c.getContext("2d")!;
    const img = ctx.getImageData(0, 0, c.width, c.height);
    return extractFeatures(img.data, c.width, c.height);
  }, []);

  const runPredict = useCallback((ex: Example[] = examples) => {
    const f = canvasFeatures();
    if (!f || !ex.length) { setPrediction(null); return; }
    setPrediction(predict(f, ex, k));
  }, [canvasFeatures, examples, k]);

  const pos = (e: React.PointerEvent) => {
    const c = canvasRef.current!;
    const r = c.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * c.width, y: ((e.clientY - r.top) / r.height) * c.height };
  };

  const onDown = (e: React.PointerEvent) => {
    drawing.current = true; last.current = pos(e);
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    onMove(e);
  };
  const onMove = (e: React.PointerEvent) => {
    if (!drawing.current) return;
    const c = canvasRef.current!; const ctx = c.getContext("2d")!;
    const p = pos(e);
    ctx.strokeStyle = "#111827"; ctx.lineWidth = brush; ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(last.current?.x ?? p.x, last.current?.y ?? p.y);
    ctx.lineTo(p.x, p.y); ctx.stroke();
    last.current = p; setHasDrawing(true);
    if (mode === "test" && live && examples.length) runPredict();
  };
  const onUp = () => {
    drawing.current = false;
    if (mode === "test" && examples.length) runPredict();
  };

  const thumb = () => {
    const c = canvasRef.current!; if (!c) return undefined;
    const t = document.createElement("canvas"); t.width = 56; t.height = 56;
    t.getContext("2d")!.drawImage(c, 0, 0, 56, 56);
    return t.toDataURL("image/png");
  };

  const addExample = () => {
    if (!hasDrawing) { flash("Draw something first, then add it as an example."); return; }
    const f = canvasFeatures(); if (!f) return;
    const ex: Example = { id: uid(), classId: selected, features: f, thumb: thumb() };
    setExamples((prev) => [...prev, ex]);
    const name = classes.find((c) => c.id === selected)?.name;
    flash(`Added to “${name}”. ${examples.filter((e) => e.classId === selected).length + 1} examples now.`);
    clearCanvas();
  };

  const loadSamples = () => {
    const made: Example[] = [];
    classes.forEach((cls, ci) => {
      const shape = SHAPES[ci % SHAPES.length];
      for (let i = 0; i < 8; i++) {
        const { data, width, height } = syntheticShape(shape, 64, 0.35, ci * 100 + i * 7 + 3);
        // thumbnail from buffer
        const t = document.createElement("canvas"); t.width = width; t.height = height;
        const tctx = t.getContext("2d")!;
        tctx.putImageData(new ImageData(new Uint8ClampedArray(data), width, height), 0, 0);
        const small = document.createElement("canvas"); small.width = 56; small.height = 56;
        small.getContext("2d")!.drawImage(t, 0, 0, 56, 56);
        made.push({ id: uid(), classId: cls.id, features: extractFeatures(data, width, height), thumb: small.toDataURL("image/png") });
      }
    });
    setExamples(made);
    flash(`Trained on ${made.length} sample shapes. Switch to Test and draw one!`);
    setMode("test"); clearCanvas();
  };

  const onUpload = (file: File | undefined) => {
    if (!file) return;
    const img = new Image();
    img.onload = () => {
      const c = canvasRef.current!; const ctx = c.getContext("2d")!;
      ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, c.width, c.height);
      const scale = Math.min(c.width / img.width, c.height / img.height);
      const w = img.width * scale, h = img.height * scale;
      ctx.drawImage(img, (c.width - w) / 2, (c.height - h) / 2, w, h);
      setHasDrawing(true);
      if (mode === "test") runPredict();
      URL.revokeObjectURL(img.src);
    };
    img.src = URL.createObjectURL(file);
  };

  const addClass = () => {
    if (classes.length >= 4) { flash("Maximum 4 classes."); return; }
    const id = uid();
    setClasses([...classes, { id, name: `Class ${classes.length + 1}`, color: COLORS[classes.length] }]);
    setSelected(id);
  };
  const removeClass = (id: string) => {
    if (classes.length <= 2) { flash("Keep at least 2 classes."); return; }
    setClasses(classes.filter((c) => c.id !== id));
    setExamples(examples.filter((e) => e.classId !== id));
    if (selected === id) setSelected(classes.find((c) => c.id !== id)!.id);
  };

  const exportModel = () => {
    const blob = new Blob([serializeModel(classes, examples)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = "teachforge-model.json"; a.click();
    URL.revokeObjectURL(a.href);
  };
  const importModel = (file: File | undefined) => {
    if (!file) return;
    file.text().then((text) => {
      const m = parseModel(text);
      if (!m) { flash("That file is not a valid TeachForge model."); return; }
      setClasses(m.classes); setExamples(m.examples); setSelected(m.classes[0].id);
      flash(`Imported ${m.examples.length} examples across ${m.classes.length} classes.`);
    });
  };

  const accuracy = useMemo(() => looAccuracy(examples, 3), [examples]);
  const counts = useMemo(() => {
    const m: Record<string, number> = {};
    examples.forEach((e) => (m[e.classId] = (m[e.classId] || 0) + 1));
    return m;
  }, [examples]);
  const predictedClass = prediction ? classes.find((c) => c.id === prediction.classId) : null;

  return (
    <main className="mx-auto max-w-6xl px-4 py-10">
      <header className="text-center">
        <p className="text-sm font-semibold uppercase tracking-widest text-sky-400">Few-shot machine learning · 100% in your browser</p>
        <h1 className="mt-2 text-4xl font-extrabold sm:text-5xl">TeachForge 🧠</h1>
        <p className="mx-auto mt-3 max-w-2xl text-slate-300">
          Teach a computer your own categories in under a minute. Draw a few examples of each class,
          then watch the AI recognise new drawings live — no API keys, nothing uploaded.
        </p>
      </header>

      {msg && <div className="mx-auto mt-5 max-w-xl rounded-xl bg-sky-500/15 px-4 py-2 text-center text-sm text-sky-200 ring-1 ring-sky-400/40">{msg}</div>}

      <div className="mt-8 grid gap-6 lg:grid-cols-[1fr_380px]">
        {/* Canvas card */}
        <section className="rounded-3xl bg-slate-900 p-5 ring-1 ring-slate-800">
          <div className="flex flex-wrap items-center gap-2">
            {(["teach", "test"] as const).map((m) => (
              <button key={m} onClick={() => { setMode(m); if (m === "test" && hasDrawing) runPredict(); }}
                className={`rounded-full px-4 py-2 text-sm font-bold capitalize ${mode === m ? "bg-sky-500 text-white" : "bg-slate-800 text-slate-300"}`}>
                {m === "teach" ? "✏️ Teach" : "🔮 Test the AI"}
              </button>
            ))}
            <span className="ml-auto text-sm text-slate-400">{examples.length} examples trained</span>
          </div>

          <canvas ref={canvasRef} width={560} height={420}
            onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerLeave={onUp}
            className="mt-4 w-full touch-none rounded-2xl bg-white shadow-inner" style={{ aspectRatio: "4/3", cursor: "crosshair" }} />

          <div className="mt-4 flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-2 text-sm text-slate-300">Brush
              <input type="range" min={4} max={26} value={brush} onChange={(e) => setBrush(+e.target.value)} />
            </label>
            <button onClick={clearCanvas} className="rounded-lg bg-slate-800 px-3 py-2 text-sm font-semibold">Clear</button>
            <label className="cursor-pointer rounded-lg bg-slate-800 px-3 py-2 text-sm font-semibold">
              Upload image
              <input type="file" accept="image/*" className="hidden" onChange={(e) => onUpload(e.target.files?.[0])} />
            </label>
            {mode === "teach" ? (
              <button onClick={addExample} className="ml-auto rounded-lg bg-emerald-500 px-4 py-2 text-sm font-bold text-white hover:bg-emerald-400">
                + Add as “{classes.find((c) => c.id === selected)?.name}”
              </button>
            ) : (
              <button onClick={() => runPredict()} disabled={!examples.length}
                className="ml-auto rounded-lg bg-fuchsia-500 px-4 py-2 text-sm font-bold text-white disabled:opacity-40">
                Predict
              </button>
            )}
          </div>

          {mode === "test" && (
            <div className="mt-4 rounded-2xl bg-slate-800/60 p-4">
              {!examples.length ? (
                <p className="text-sm text-slate-300">Train some examples first — or press <b>Load sample shapes</b> for an instant demo.</p>
              ) : prediction && predictedClass ? (
                <>
                  <p className="text-lg">AI says: <b style={{ color: predictedClass.color }}>{predictedClass.name}</b>
                    <span className="ml-2 text-sm text-slate-400">{Math.round(prediction.confidence * 100)}% confident</span></p>
                  <div className="mt-3 space-y-2">
                    {classes.map((c) => (
                      <div key={c.id} className="flex items-center gap-2 text-sm">
                        <span className="w-24 truncate">{c.name}</span>
                        <div className="h-3 flex-1 overflow-hidden rounded-full bg-slate-700">
                          <div className="h-full rounded-full transition-all" style={{ width: `${(prediction.scores[c.id] || 0) * 100}%`, background: c.color }} />
                        </div>
                        <span className="w-10 text-right text-slate-400">{Math.round((prediction.scores[c.id] || 0) * 100)}%</span>
                      </div>
                    ))}
                  </div>
                  <p className="mt-3 text-xs text-slate-400">Nearest neighbours it compared against:</p>
                  <div className="mt-1 flex gap-2">
                    {prediction.neighbours.map((n) => (
                      <figure key={n.example.id} className="text-center">
                        {n.example.thumb
                          ? <img src={n.example.thumb} alt="" className="h-12 w-12 rounded-lg bg-white ring-2" style={{ ["--tw-ring-color" as any]: classes.find((c) => c.id === n.example.classId)?.color }} />
                          : <div className="flex h-12 w-12 items-center justify-center rounded-lg bg-slate-700 text-xs">?</div>}
                        <figcaption className="mt-1 text-[10px] text-slate-400">{classes.find((c) => c.id === n.example.classId)?.name}<br />d={n.distance.toFixed(2)}</figcaption>
                      </figure>
                    ))}
                  </div>
                </>
              ) : (
                <p className="text-sm text-slate-300">Draw something above{live ? " — prediction updates as you draw." : " and press Predict."}</p>
              )}
              <label className="mt-3 flex items-center gap-2 text-sm text-slate-300">
                <input type="checkbox" checked={live} onChange={(e) => setLive(e.target.checked)} /> Live prediction while drawing
              </label>
            </div>
          )}
        </section>

        {/* Classes card */}
        <aside className="space-y-6">
          <section className="rounded-3xl bg-slate-900 p-5 ring-1 ring-slate-800">
            <div className="flex items-center justify-between">
              <h2 className="font-bold">Your classes</h2>
              <button onClick={addClass} className="rounded-lg bg-slate-800 px-2 py-1 text-xs font-semibold">+ Class</button>
            </div>
            <div className="mt-3 space-y-3">
              {classes.map((c) => (
                <div key={c.id} className={`rounded-2xl p-3 ring-1 ${selected === c.id ? "bg-slate-800 ring-sky-400/60" : "bg-slate-800/40 ring-slate-800"}`}>
                  <div className="flex items-center gap-2">
                    <span className="h-3 w-3 shrink-0 rounded-full" style={{ background: c.color }} />
                    <input value={c.name} maxLength={24}
                      onChange={(e) => setClasses(classes.map((x) => x.id === c.id ? { ...x, name: e.target.value } : x))}
                      className="w-full min-w-0 bg-transparent font-semibold outline-none" />
                    <span className="shrink-0 text-xs text-slate-400">{counts[c.id] || 0} ex.</span>
                    <button onClick={() => removeClass(c.id)} title="Remove class" className="shrink-0 text-slate-500 hover:text-red-400">✕</button>
                  </div>
                  <button onClick={() => { setSelected(c.id); setMode("teach"); }}
                    className="mt-2 w-full rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-200">
                    {selected === c.id ? "● Teaching this class" : "Teach this class"}
                  </button>
                  {!!counts[c.id] && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {examples.filter((e) => e.classId === c.id).slice(-12).map((e) => (
                        <span key={e.id} className="group relative">
                          {e.thumb ? <img src={e.thumb} alt="" className="h-9 w-9 rounded bg-white" /> : <span className="flex h-9 w-9 items-center justify-center rounded bg-slate-700 text-[10px]">ex</span>}
                          <button title="Delete example" onClick={() => setExamples(examples.filter((x) => x.id !== e.id))}
                            className="absolute -right-1 -top-1 hidden h-4 w-4 rounded-full bg-red-500 text-[10px] leading-4 text-white group-hover:block">✕</button>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>

            <button onClick={loadSamples} className="mt-4 w-full rounded-xl bg-sky-500 px-4 py-2.5 font-bold text-white hover:bg-sky-400">
              ⚡ Load sample shapes (instant demo)
            </button>
            <div className="mt-3 grid grid-cols-2 gap-2 text-sm">
              <button onClick={exportModel} disabled={!examples.length} className="rounded-lg bg-slate-800 px-3 py-2 font-semibold disabled:opacity-40">Export model</button>
              <label className="cursor-pointer rounded-lg bg-slate-800 px-3 py-2 text-center font-semibold">
                Import model
                <input type="file" accept="application/json" className="hidden" onChange={(e) => importModel(e.target.files?.[0])} />
              </label>
            </div>
            {!!examples.length && (
              <button onClick={() => { setExamples([]); setPrediction(null); localStorage.removeItem("teachforge-model"); }}
                className="mt-2 w-full rounded-lg px-3 py-1.5 text-xs font-semibold text-red-300 hover:bg-red-500/10">
                Forget everything (reset model)
              </button>
            )}
          </section>

          <section className="rounded-3xl bg-slate-900 p-5 ring-1 ring-slate-800">
            <h2 className="font-bold">Model report</h2>
            <dl className="mt-3 space-y-2 text-sm">
              <div className="flex justify-between"><dt className="text-slate-400">Training examples</dt><dd className="font-bold">{examples.length}</dd></div>
              <div className="flex justify-between"><dt className="text-slate-400">Classes</dt><dd className="font-bold">{classes.length}</dd></div>
              <div className="flex justify-between"><dt className="text-slate-400">Cross-validation accuracy</dt>
                <dd className="font-bold">{accuracy === null ? "— (need 4+ examples)" : `${Math.round(accuracy * 100)}%`}</dd></div>
              <div className="flex items-center justify-between"><dt className="text-slate-400">Neighbours (k)</dt>
                <dd><input type="range" min={1} max={9} step={2} value={k} onChange={(e) => setK(+e.target.value)} className="w-24" /> <b>{k}</b></dd></div>
            </dl>
            {accuracy !== null && (
              <div className="mt-3 h-3 overflow-hidden rounded-full bg-slate-800">
                <div className="h-full bg-emerald-400 transition-all" style={{ width: `${accuracy * 100}%` }} />
              </div>
            )}
            <p className="mt-3 text-xs leading-relaxed text-slate-400">
              Accuracy is measured honestly with leave-one-out cross-validation: each example is hidden
              once and the model must guess it from the rest. More varied examples = smarter AI.
            </p>
          </section>
        </aside>
      </div>

      <section className="mt-8 grid gap-4 sm:grid-cols-3">
        {[
          ["1 · Features", "Every drawing becomes a 272-number fingerprint: a bounding-box-normalised 16×16 ink-density grid (so position and size do not matter), a colour histogram and shape ratios."],
          ["2 · Few-shot k-NN", "No giant training run — the model memorises your examples and compares new drawings to the k nearest ones, weighted by distance."],
          ["3 · Private by design", "Everything runs in your browser with TypeScript. Your drawings and model never leave the device; export is a plain JSON file you own."],
        ].map(([t, d]) => (
          <article key={t} className="rounded-3xl bg-slate-900 p-5 ring-1 ring-slate-800">
            <h3 className="font-bold text-sky-300">{t}</h3><p className="mt-2 text-sm text-slate-300">{d}</p>
          </article>
        ))}
      </section>

      <footer className="mt-10 text-center text-sm text-slate-500">
        TeachForge — built with Next.js, TypeScript & Tailwind CSS · Day 16 of building in public
      </footer>
    </main>
  );
}
