import { preprocess, softmax, normalizedEntropy, colorfulness, normalizeCam, colormap } from "./core.js";

const $ = (id) => document.getElementById(id);
const MODEL_URL = "model/brain_tumor.onnx";
const LOW_CONFIDENCE = 0.6;   // en dessous : avertissement
const COLOR_THRESHOLD = 0.08; // au-dessus : l'image n'est probablement pas une IRM
// Règle de sécurité : « Absence de tumeur » n'est affiché que si le modèle est
// quasi certain. En dessous de ce seuil, le résultat devient « À revoir ».
// Valeur lue dans meta.json ("healthy_threshold") si présente, sinon 0,90
// (choisi sur le jeu de test : 53 → 26 tumeurs ratées, 1 fausse alerte).
const DEFAULT_HEALTHY_THRESHOLD = 0.9;

const LABELS_FR = {
  "Glioma": "Gliome",
  "Meningioma": "Méningiome",
  "Pituitary": "Tumeur hypophysaire",
  "No Tumor": "Absence de tumeur",
};

let session = null, meta = null, sourceImage = null, last = null;

// ---------- Chargement du modèle (avec progression) ----------
async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Téléchargement impossible (${res.status}) : ${url}`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const buf = new Uint8Array(total);
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf.set(value, received);
    received += value.length;
    onProgress(received / total);
  }
  return buf;
}

async function loadModel() {
  const status = $("model-status");
  try {
    meta = await (await fetch("model/meta.json")).json();
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const bytes = await fetchWithProgress(MODEL_URL, (p) => {
      status.textContent = `Chargement du modèle… ${Math.round(p * 100)} %`;
      $("model-bar").style.width = `${p * 100}%`;
    });
    status.textContent = "Initialisation…";
    session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    status.textContent = "Modèle prêt — l'analyse se fait entièrement sur votre appareil.";
    $("model-progress").classList.add("done");
    updateButton();
  } catch (e) {
    console.error(e);
    status.textContent = `Erreur de chargement du modèle : ${e.message}`;
    status.classList.add("error");
  }
}

// ---------- Image ----------
function updateButton() {
  $("analyze").disabled = !(session && sourceImage);
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showNotice("Format non reconnu. Utilisez une image PNG ou JPG.", "error");
    return;
  }
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    sourceImage = img;
    last = null;
    drawPreview();
    $("results").hidden = true;
    $("notices").innerHTML = "";
    $("preview-wrap").hidden = false;
    $("file-name").textContent = file.name;
    updateButton();
  };
  img.onerror = () => showNotice("Impossible de lire cette image.", "error");
  img.src = url;
}

function getPixels(img) {
  const c = document.createElement("canvas");
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(img, 0, 0);
  return ctx.getImageData(0, 0, c.width, c.height);
}

function drawPreview() {
  const canvas = $("preview");
  const img = sourceImage;
  const maxW = canvas.parentElement.clientWidth || 512;
  const scale = Math.min(1, maxW / img.naturalWidth, 512 / img.naturalHeight);
  canvas.width = Math.round(img.naturalWidth * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  if (last && $("cam-toggle").checked) {
    const k = Number($("cam-class").value);
    const [h, w] = last.camShape;
    const cam = normalizeCam(last.cam.subarray(k * h * w, (k + 1) * h * w));
    // Intensité proportionnelle à la probabilité de la classe : une classe à 2 %
    // donne une carte presque invisible (évite les « fausses » taches rouges).
    const weight = last.probs[k] / Math.max(...last.probs);
    const small = document.createElement("canvas");
    small.width = w; small.height = h;
    const sctx = small.getContext("2d");
    const id = sctx.createImageData(w, h);
    for (let i = 0; i < cam.length; i++) {
      const [r, g, b] = colormap(cam[i]);
      id.data.set([r, g, b, Math.round(255 * weight * Math.pow(cam[i], 1.2))], i * 4);
    }
    sctx.putImageData(id, 0, 0);
    ctx.globalAlpha = Number($("cam-opacity").value);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(small, 0, 0, canvas.width, canvas.height);
    ctx.globalAlpha = 1;
  }
}

// ---------- Inférence ----------
async function analyze() {
  const btn = $("analyze");
  btn.disabled = true;
  btn.textContent = "Analyse en cours…";
  $("notices").innerHTML = "";
  try {
    const { data, width, height } = getPixels(sourceImage);
    const size = meta.input_size;
    const input = preprocess(data, width, height, size, meta.mean, meta.std);
    const t0 = performance.now();
    const out = await session.run({ input: new ort.Tensor("float32", input, [1, 3, size, size]) });
    const ms = performance.now() - t0;
    const probs = softmax(out.logits.data);
    const camDims = out.cam.dims; // [1, K, h, w]
    last = { probs, cam: out.cam.data, camShape: [camDims[2], camDims[3]] };
    renderResults(probs, ms, colorfulness(data));
  } catch (e) {
    console.error(e);
    showNotice(`Erreur pendant l'analyse : ${e.message}`, "error");
  } finally {
    btn.textContent = "Analyser l'image";
    updateButton();
  }
}

function label(name) { return LABELS_FR[name] ? `${LABELS_FR[name]}` : name; }

function renderResults(probs, ms, color) {
  const classes = meta.classes;
  const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const [pTop, iTop] = order[0];

  const healthyThreshold = Number(meta.healthy_threshold ?? DEFAULT_HEALTHY_THRESHOLD);
  const uncertainHealthy = classes[iTop] === "No Tumor" && pTop < healthyThreshold;
  $("pred-label").style.color = uncertainHealthy ? "#f2b84b" : "";
  $("pred-conf").style.color = uncertainHealthy ? "#f2b84b" : "";

  if (uncertainHealthy) {
    $("pred-label").textContent = "⚠️ À revoir par un radiologue";
    $("pred-sub").textContent = `Le modèle penche vers « Absence de tumeur », sans certitude suffisante pour l'exclure.`;
  } else {
    $("pred-label").textContent = label(classes[iTop]);
    $("pred-sub").textContent = classes[iTop];
  }
  $("pred-conf").textContent = `${(pTop * 100).toFixed(1)} %`;
  $("timing").textContent = `Inférence locale : ${ms.toFixed(0)} ms`;

  const list = $("probs");
  list.innerHTML = "";
  for (const [p, i] of order) {
    const row = document.createElement("div");
    row.className = "prob-row" + (i === iTop ? " top" : "");
    row.innerHTML = `<span class="prob-name">${label(classes[i])}</span>
      <span class="prob-track"><span class="prob-fill" style="width:${(p * 100).toFixed(1)}%"></span></span>
      <span class="prob-val">${(p * 100).toFixed(1)} %</span>`;
    list.appendChild(row);
  }

  const sel = $("cam-class");
  sel.innerHTML = classes.map((c, i) => `<option value="${i}">${label(c)}</option>`).join("");
  sel.value = String(iTop);

  if (uncertainHealthy) {
    showNotice(`Règle de sécurité : une absence de tumeur n'est annoncée que si sa probabilité atteint ${(healthyThreshold * 100).toFixed(0)} %. Ici, elle est de ${(pTop * 100).toFixed(1)} % : une tumeur ne peut pas être écartée. Faites relire l'examen par un radiologue.`, "warn");
  }
  if (color > COLOR_THRESHOLD) {
    showNotice("Cette image est en couleur : elle ne ressemble pas à une IRM. Le modèle classe n'importe quelle image dans l'une des 4 catégories ; ce résultat n'a probablement aucun sens.", "warn");
  }
  if (pTop < LOW_CONFIDENCE || normalizedEntropy(probs) > 0.6) {
    showNotice("Confiance faible : le modèle hésite entre plusieurs classes. Ne tirez aucune conclusion de ce résultat.", "warn");
  }

  $("results").hidden = false;
  drawPreview();
}

function showNotice(text, kind = "warn") {
  const d = document.createElement("div");
  d.className = `notice ${kind}`;
  d.textContent = text;
  $("notices").appendChild(d);
}

// ---------- Événements ----------
const drop = $("drop");
$("file").addEventListener("change", (e) => handleFile(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
window.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f) handleFile(f);
});
$("analyze").addEventListener("click", analyze);
["cam-toggle", "cam-class", "cam-opacity"].forEach((id) => $(id).addEventListener("input", drawPreview));
window.addEventListener("resize", () => sourceImage && drawPreview());

loadModel();
