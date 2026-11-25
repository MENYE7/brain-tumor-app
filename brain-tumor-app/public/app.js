import { preprocess, softmax, normalizedEntropy, colorfulness, normalizeCam, colormap,
         maskContour, maxDiameter, headFraction } from "./core.js";

const $ = (id) => document.getElementById(id);
const LOW_CONFIDENCE = 0.6;   // en dessous : avertissement
const COLOR_THRESHOLD = 0.08; // au-dessus : l'image n'est probablement pas une IRM
// Règle de sécurité : « Absence de tumeur » n'est affiché que si le modèle est
// assez sûr. Seuil lu dans meta.json ("healthy_threshold"), sinon 0,90.
const DEFAULT_HEALTHY_THRESHOLD = 0.9;

const LABELS_FR = {
  "Glioma": "Gliome",
  "Meningioma": "Méningiome",
  "Pituitary": "Tumeur hypophysaire",
  "No Tumor": "Absence de tumeur",
};

let session = null, meta = null, sourceImage = null, last = null;
// Module 2 (segmentation) : chargé seulement quand une tumeur est suspectée
let segSession = null, segMeta = null, segLoading = null, segUnavailable = false, seg = null;

// ---------- Chargement des modèles ----------
async function fetchJSON(url) {
  // « no-cache » : le navigateur revérifie à chaque visite (mises à jour visibles tout de suite)
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`Téléchargement impossible (${res.status}) : ${url}`);
  return res.json();
}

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
    meta = await fetchJSON("model/meta.json");
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    // Le numéro de version force le téléchargement du nouveau modèle après une mise à jour
    const url = `model/brain_tumor.onnx?v=${encodeURIComponent(meta.version || meta.healthy_threshold || "1")}`;
    const bytes = await fetchWithProgress(url, (p) => {
      status.textContent = `Chargement du modèle… ${Math.round(p * 100)} %`;
      $("model-bar").style.width = `${p * 100}%`;
    });
    status.textContent = "Initialisation…";
    session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    status.textContent = "Modèle prêt — l'analyse se fait entièrement sur votre appareil.";
    $("model-progress").classList.add("done");
    const archName = { efficientnet_v2_s: "EfficientNetV2-S", resnet50: "ResNet-50" }[meta.arch] || meta.arch;
    if ($("arch-name") && archName) $("arch-name").textContent = archName;
    updateButton();
  } catch (e) {
    console.error(e);
    status.textContent = `Erreur de chargement du modèle : ${e.message}`;
    status.classList.add("error");
  }
}

function loadSegModel() {
  if (segSession || segUnavailable) return Promise.resolve(segSession);
  if (segLoading) return segLoading;
  segLoading = (async () => {
    try {
      segMeta = await fetchJSON("model/seg_meta.json");
      const bytes = await fetchWithProgress(`model/seg.onnx?v=${encodeURIComponent(segMeta.version || "1")}`, (p) => {
        $("seg-status").textContent = `Chargement du module de délimitation… ${Math.round(p * 100)} %`;
      });
      segSession = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      if (!$("fov").dataset.touched) $("fov").value = segMeta.default_fov_mm || 250;
      return segSession;
    } catch (e) {
      console.warn("Module de délimitation indisponible :", e.message);
      segUnavailable = true;
      return null;
    } finally {
      segLoading = null;
    }
  })();
  return segLoading;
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
    seg = null;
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

/** Agrandit la carte de probabilité (S×S) à la taille voulue, en douceur, puis la binarise. */
function upsampleMask(prob, S, w, h, thr) {
  const small = document.createElement("canvas");
  small.width = S; small.height = S;
  const sctx = small.getContext("2d");
  const id = sctx.createImageData(S, S);
  for (let i = 0; i < S * S; i++) {
    const v = Math.round(prob[i] * 255);
    id.data[4 * i] = v; id.data[4 * i + 3] = 255;
  }
  sctx.putImageData(id, 0, 0);
  const big = document.createElement("canvas");
  big.width = w; big.height = h;
  const bctx = big.getContext("2d", { willReadFrequently: true });
  bctx.imageSmoothingEnabled = true;
  bctx.imageSmoothingQuality = "high";
  bctx.drawImage(small, 0, 0, w, h);
  const d = bctx.getImageData(0, 0, w, h).data;
  const mask = new Uint8Array(w * h);
  const t = thr * 255;
  for (let i = 0; i < w * h; i++) mask[i] = d[4 * i] >= t ? 1 : 0;
  return mask;
}

function drawPreview() {
  const canvas = $("preview");
  const img = sourceImage;
  const maxW = canvas.parentElement.clientWidth || 512;
  const scale = Math.min(1, maxW / img.naturalWidth, 512 / img.naturalHeight);
  canvas.width = Math.round(img.naturalWidth * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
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

  // Module 2 : contour de la tumeur
  if (seg && seg.count > 0 && $("seg-toggle").checked) {
    const W = canvas.width, H = canvas.height;
    const mask = upsampleMask(seg.prob, seg.S, W, H, seg.thr);
    const overlay = ctx.getImageData(0, 0, W, H);
    const o = overlay.data;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (!mask[i]) continue;
        const edge = x === 0 || y === 0 || x === W - 1 || y === H - 1 ||
          !mask[i - 1] || !mask[i + 1] || !mask[i - W] || !mask[i + W];
        const p = 4 * i;
        if (edge) { o[p] = 0; o[p + 1] = 255; o[p + 2] = 120; }
        else { o[p] = o[p] * 0.75 + 0 * 0.25; o[p + 1] = o[p + 1] * 0.75 + 255 * 0.25; o[p + 2] = o[p + 2] * 0.75 + 120 * 0.25; }
      }
    }
    ctx.putImageData(overlay, 0, 0);
  }
}

// ---------- Inférence ----------
async function analyze() {
  const btn = $("analyze");
  btn.disabled = true;
  btn.textContent = "Analyse en cours…";
  $("notices").innerHTML = "";
  seg = null;
  try {
    const pix = getPixels(sourceImage);
    const { data, width, height } = pix;
    const size = meta.input_size;
    const input = preprocess(data, width, height, size, meta.mean, meta.std);
    const t0 = performance.now();
    const out = await session.run({ input: new ort.Tensor("float32", input, [1, 3, size, size]) });
    const ms = performance.now() - t0;
    const probs = softmax(out.logits.data);
    const camDims = out.cam.dims; // [1, K, h, w]
    last = { probs, cam: out.cam.data, camShape: [camDims[2], camDims[3]] };
    const suspect = renderResults(probs, ms, colorfulness(data));
    await runSegmentation(pix, suspect);
  } catch (e) {
    console.error(e);
    showNotice(`Erreur pendant l'analyse : ${e.message}`, "error");
  } finally {
    btn.textContent = "Analyser l'image";
    updateButton();
  }
}

async function runSegmentation(pix, suspect) {
  const box = $("seg-section");
  box.hidden = false;
  $("seg-metrics").hidden = true;
  $("seg-controls").hidden = true;
  $("cam-toggle").checked = true; // Grad-CAM visible tant qu'aucun contour n'est tracé
  if (!suspect) {
    $("seg-status").textContent = "Aucune délimitation : le modèle n'a pas détecté de tumeur.";
    return;
  }
  $("seg-status").textContent = "Chargement du module de délimitation…";
  const s = await loadSegModel();
  if (!s) {
    $("seg-status").textContent = "Module de délimitation non disponible sur ce site.";
    return;
  }
  const S = segMeta.input_size;
  const x = preprocess(pix.data, pix.width, pix.height, S, segMeta.mean, segMeta.std);
  const out = await s.run({ input: new ort.Tensor("float32", x, [1, 3, S, S]) });
  const prob = out.prob.data;
  const thr = segMeta.threshold ?? 0.5;
  // Statistiques à la résolution d'origine de l'image (lissée)
  const W = pix.width, H = pix.height;
  const scale = Math.min(1, 1024 / Math.max(W, H)); // limite le calcul pour les très grandes images
  const w = Math.round(W * scale), h = Math.round(H * scale);
  const mask = upsampleMask(prob, S, w, h, thr);
  const { count, contour } = maskContour(mask, w, h);
  seg = { prob, S, thr, count, contour, w, h, W, H, head: headFraction(pix.data) };
  if (count === 0) {
    $("seg-status").textContent = "Le module n'a pas délimité de zone tumorale nette sur cette coupe. Cela n'exclut pas une tumeur.";
    drawPreview();
    return;
  }
  $("seg-status").textContent = "";
  // Contour disponible : on masque Grad-CAM par défaut pour éviter de confondre
  // « ce qui a influencé le diagnostic » et « où se trouve la tumeur ».
  $("cam-toggle").checked = false;
  $("seg-controls").hidden = false;
  $("seg-metrics").hidden = false;
  updateSegMetrics();
  drawPreview();
}

function updateSegMetrics() {
  if (!seg || !seg.count) return;
  const fov = Math.max(50, Math.min(500, Number($("fov").value) || 250));
  const frac = seg.count / (seg.w * seg.h);            // part de l'image
  const pxmm = fov / seg.W;                              // taille d'un pixel d'origine (mm)
  const areaMm2 = frac * seg.W * seg.H * pxmm * pxmm;
  const diamMm = maxDiameter(seg.contour, (seg.W / seg.w) * pxmm, (seg.H / seg.h) * pxmm);
  $("m-area").textContent = `${(areaMm2 / 100).toFixed(1)} cm²`;
  $("m-diam").textContent = `${(diamMm / 10).toFixed(1)} cm`;
  $("m-part").textContent = `${(100 * frac / Math.max(seg.head, 1e-6)).toFixed(1)} %`;
}

function label(name) { return LABELS_FR[name] ? `${LABELS_FR[name]}` : name; }

/** Affiche le résultat ; renvoie true si une tumeur est suspectée (module 2 à lancer). */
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
  return classes[iTop] !== "No Tumor" || uncertainHealthy;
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
["cam-toggle", "cam-class", "cam-opacity", "seg-toggle"].forEach((id) => $(id).addEventListener("input", drawPreview));
$("fov").addEventListener("input", () => { $("fov").dataset.touched = "1"; updateSegMetrics(); });
window.addEventListener("resize", () => sourceImage && drawPreview());

loadModel();
