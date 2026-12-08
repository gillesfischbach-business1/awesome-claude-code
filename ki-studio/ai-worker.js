// Runs open-source models fully in the browser (transformers.js + ONNX Runtime).
// Two modes:
//  - artifact mode: model files come from the person (added once, kept in their browser), configs from ./models/
//  - local mode (e.g. GitHub Pages): models download once from Hugging Face and stay in the browser cache
// The library ships with the page where possible; if it is not there (the GitHub copy leaves it out),
// the identical published file comes from jsDelivr.
// Requests that arrive while the library is still loading wait here.
const early = [];
self.onmessage = (e) => early.push(e);
let T;
try { T = await import("./vendor/transformers.min.js"); }
catch (e) { T = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js"); }
const {
  env, pipeline, AutoModel, AutoProcessor, AutoModelForVision2Seq, RawImage,
  TextStreamer, InterruptableStoppingCriteria,
} = T;

const base = new URL("./", self.location.href).href;
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = "./models/"; // relative: transformers.js only checks local files on relative paths
env.useBrowserCache = false;
env.useWasmCache = false;
env.backends.onnx.wasm.wasmPaths = {
  mjs: base + "vendor/ort-wasm-simd-threaded.asyncify.mjs",
  wasm: base + "vendor/ort-wasm-simd-threaded.asyncify.wasm",
};
env.backends.onnx.wasm.numThreads = 1;
env.backends.onnx.wasm.proxy = false;

let remote = false;
function useRemote() {
  if (remote) return;
  remote = true;
  env.allowRemoteModels = true;
  env.allowLocalModels = false;
  env.useBrowserCache = true; // downloaded once, then offline
}

// Own fetch: reports download progress for large files without a second metadata download.
let curId = null;
const blobs = {}; // model files the person added (artifact mode), by path below models/
env.fetch = async (url, opts) => {
  const u = String(url);
  for (const k in blobs) if (u.endsWith(k)) return new Response(blobs[k], { status: 200, headers: { "content-length": String(blobs[k].size) } });
  const r = await fetch(url, opts);
  const total = +r.headers.get("content-length");
  if (!r.ok || !r.body || !total || total < 1e6 || curId == null) return r;
  const id = curId, file = u.split("/").pop().split("?")[0], reader = r.body.getReader();
  let loaded = 0, last = 0;
  const stream = new ReadableStream({
    async pull(c) {
      const { done, value } = await reader.read();
      if (done) { self.postMessage({ id, type: "progress", file, loaded: total, total }); c.close(); return; }
      loaded += value.length;
      const now = Date.now();
      if (now - last > 200) { last = now; self.postMessage({ id, type: "progress", file, loaded, total }); }
      c.enqueue(value);
    },
    cancel(reason) { return reader.cancel(reason); },
  });
  return new Response(stream, { status: r.status, statusText: r.statusText, headers: r.headers });
};

// Which model each task uses: [local name (artifact mode), Hugging Face repo (local mode)].
const ID = {
  asr: { tiny: ["whisper-tiny", "Xenova/whisper-tiny"], base: [null, "onnx-community/whisper-base"] },
  upscale: ["swin2sr-x2", "Xenova/swin2SR-lightweight-x2-64"],
  depth: ["depth-anything", "Xenova/depth-anything-small-hf"],
  matte: ["modnet", "Xenova/modnet"],
  llm: { small: "onnx-community/Qwen2.5-0.5B-Instruct", large: "onnx-community/gemma-3-1b-it-ONNX" },
  vlm: "HuggingFaceTB/SmolVLM-256M-Instruct",
};
const pick = (pair) => (remote ? pair[1] : pair[0]);

async function hasGPU() {
  try { return !!(self.navigator.gpu && (await self.navigator.gpu.requestAdapter())); } catch (e) { return false; }
}

const cache = {};
async function load(kind, opt) {
  const key = kind + ":" + (opt || "");
  if (cache[key]) return cache[key];
  let p;
  if (kind === "asr") {
    const id = pick(ID.asr[opt] || ID.asr.tiny) || pick(ID.asr.tiny);
    p = pipeline("automatic-speech-recognition", id, { dtype: { encoder_model: "q8", decoder_model_merged: "q8" }, device: "wasm" });
  } else if (kind === "upscale") p = pipeline("image-to-image", pick(ID.upscale), { dtype: "q8", device: "wasm" });
  else if (kind === "depth") p = pipeline("depth-estimation", pick(ID.depth), { dtype: "q8", device: "wasm" });
  else if (kind === "matte") p = Promise.all([
    AutoModel.from_pretrained(pick(ID.matte), { dtype: "q8", device: "wasm" }),
    AutoProcessor.from_pretrained(pick(ID.matte)),
  ]);
  else if (kind === "llm") p = (async () => {
    const gpu = await hasGPU();
    const size = opt === "large" ? "large" : "small";
    // Gemma q4f16 (WebGPU) keeps its weights in a separate data file; its int8 file (CPU) is self-contained.
    const mk = (device, dtype, ext) => pipeline("text-generation", ID.llm[size], { device, dtype, use_external_data_format: !!ext });
    let gen = null, device = "wasm";
    if (gpu) { try { gen = await mk("webgpu", "q4f16", size === "large"); device = "webgpu"; } catch (e) { gen = null; } }
    if (!gen) gen = await mk("wasm", size === "large" ? "int8" : "q8"); // int8: the q4 file needs an operator the CPU backend lacks
    return { gen, device, size };
  })();
  else if (kind === "vlm") p = (async () => {
    const gpu = await hasGPU();
    const dtype = { embed_tokens: "q8", vision_encoder: "q4", decoder_model_merged: "q4" };
    const proc = await AutoProcessor.from_pretrained(ID.vlm);
    let model = null;
    if (gpu) { try { model = await AutoModelForVision2Seq.from_pretrained(ID.vlm, { dtype, device: "webgpu" }); } catch (e) { model = null; } }
    if (!model) model = await AutoModelForVision2Seq.from_pretrained(ID.vlm, { dtype, device: "wasm" });
    return { proc, model };
  })();
  cache[key] = p;
  try { return await p; } catch (e) { delete cache[key]; throw e; }
}

const toPlain = (img) => ({ width: img.width, height: img.height, channels: img.channels, data: img.data });
const stopper = new InterruptableStoppingCriteria();
let abortReq = false; // a stop that arrives while the model is still loading

const handle = async ({ data: m }) => {
  if (m.kind === "abort") { abortReq = true; stopper.interrupt(); return; }
  const { id, kind } = m;
  if (kind === "llm") abortReq = false;
  if (m.remote) useRemote();
  if (m.files) Object.assign(blobs, m.files);
  curId = id;
  try {
    const opt = kind === "asr" ? m.model : kind === "llm" ? m.size : "";
    const model = await load(kind, opt);
    self.postMessage({ id, type: "status", text: "Rechnet …" });
    let result;
    if (kind === "asr") {
      const out = await model(m.audio, {
        language: m.language || null, task: "transcribe",
        chunk_length_s: 30, stride_length_s: 5, return_timestamps: true,
      });
      result = { text: out.text, chunks: (out.chunks || []).map((c) => ({ text: c.text, ts: c.timestamp })) };
    } else if (kind === "upscale") {
      result = toPlain(await model(await RawImage.fromBlob(m.blob)));
    } else if (kind === "depth") {
      result = toPlain((await model(await RawImage.fromBlob(m.blob))).depth);
    } else if (kind === "matte") {
      const [net, proc] = model;
      const img = await RawImage.fromBlob(m.blob);
      const { pixel_values } = await proc(img);
      const { output } = await net({ input: pixel_values });
      const mask = await RawImage.fromTensor(output[0].mul(255).to("uint8")).resize(img.width, img.height);
      result = toPlain(mask);
    } else if (kind === "llm") {
      const { gen, device, size } = model;
      stopper.reset();
      if (abortReq) stopper.interrupt();
      let acc = "", n = 0;
      const max = m.max || 900;
      const streamer = new TextStreamer(gen.tokenizer, {
        skip_prompt: true, skip_special_tokens: true,
        callback_function: (t) => { acc += t; self.postMessage({ id, type: "token", text: acc }); },
        token_callback_function: () => { n++; },
      });
      const out = await gen(m.messages, { max_new_tokens: max, do_sample: false, repetition_penalty: 1.1, streamer, stopping_criteria: stopper });
      const last = out[0].generated_text;
      const text = Array.isArray(last) ? last[last.length - 1].content : String(last);
      result = { text: String(text).trim(), truncated: n >= max, device, size };
    } else if (kind === "vlm") {
      const { proc, model: vlm } = model;
      const img = await RawImage.fromBlob(m.blob);
      const msgs = [{ role: "user", content: [{ type: "image" }, { type: "text", text: "Describe this image in detail: main subject, setting, style, lighting, colors, composition and camera angle. Mention any visible text." }] }];
      const prompt = proc.apply_chat_template(msgs, { add_generation_prompt: true });
      const inputs = await proc(prompt, [img], { do_image_splitting: false });
      const ids = await vlm.generate({ ...inputs, max_new_tokens: 320, do_sample: false, repetition_penalty: 1.1 });
      const txt = proc.batch_decode(ids.slice(null, [inputs.input_ids.dims.at(-1), null]), { skip_special_tokens: true });
      result = { text: String(txt[0] || "").trim() };
    }
    self.postMessage({ id, type: "done", result });
  } catch (e) {
    self.postMessage({ id, type: "error", text: String((e && e.message) || e) });
  }
};

self.onmessage = handle;
for (const e of early.splice(0)) handle(e);
