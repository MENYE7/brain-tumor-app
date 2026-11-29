import { preprocess, softmax, normalizedEntropy, colorfulness, normalizeCam, colormap,
         maskContour, maxDiameter, headFraction, filterComponents } from "./core.js";

const $ = (id) => document.getElementById(id);
const LOW_CONFIDENCE = 0.6;   // en dessous : avertissement
const COLOR_THRESHOLD = 0.08; // au-dessus : l'image n'est probablement pas un examen d'imagerie
const DEFAULT_HEALTHY_THRESHOLD = 0.9; // seuil de sécurité si meta.json n'en fournit pas

// ---------- Les deux modules : IRM (tumeurs) et scanner (AVC) ----------
const MODES = {
  irm: {
    meta: "model/meta.json", onnx: "model/brain_tumor.onnx",
    segMeta: "model/seg_meta.json", segOnnx: "model/seg.onnx",
    negative: "No Tumor",
    labels: { Glioma: "Gliome", Meningioma: "Méningiome", Pituitary: "Tumeur hypophysaire", "No Tumor": "Absence de tumeur" },
    subtitle: "Tumeurs cérébrales sur IRM · Projet IA Neurologie",
    dropTitle: "Déposez une IRM ici",
    segTitle: "Délimitation de la tumeur", segTag: "module 2",
    noLesion: "Aucune délimitation : le modèle n'a pas détecté de tumeur.",
    reviewSub: "Le modèle penche vers « Absence de tumeur », sans certitude suffisante pour l'exclure.",
    segDesc: "Contour vert tracé par un second modèle (U-Net) entraîné sur 3 064 coupes IRM T1 avec contraste annotées par des experts (jeu de Jun Cheng, Figshare, CC BY 4.0). Les mesures en cm supposent le champ de vue indiqué : remplacez-le par celui de l'examen pour une mesure exacte. Estimation sur une seule coupe 2D, moins fiable sur les séquences T2/FLAIR.",
    unavailable: "Module IRM indisponible sur ce site.",
  },
  ct: {
    meta: "model/ct_meta.json", onnx: "model/ct_cls.onnx",
    segMeta: "model/ct_seg_meta.json", segOnnx: "model/ct_seg.onnx",
    negative: "Normal",
    labels: { Hemorrhage: "Hémorragie intracrânienne", Ischemia: "AVC ischémique (lésion visible)", Normal: "Pas de lésion visible" },
    subtitle: "AVC sur scanner cérébral sans injection · Projet IA Neurologie",
    dropTitle: "Déposez une coupe de scanner cérébral ici",
    segTitle: "Délimitation de la lésion", segTag: "module 3",
    noLesion: "Aucune délimitation : le modèle n'a pas détecté de lésion sur cette coupe.",
    reviewSub: "Le modèle penche vers « Pas de lésion visible », sans certitude suffisante pour l'exclure.",
    segDesc: "Contour vert tracé par un second modèle (U-Net) entraîné sur des scanners sans injection annotés par des radiologues (ministère turc de la Santé, TEKNOFEST 2021). Les mesures en cm supposent le champ de vue indiqué. Estimation sur une seule coupe 2D.",
    unavailable: "Le module Scanner · AVC n'est pas encore installé sur ce site (fichiers ct_cls.onnx / ct_meta.json absents).",
  },
};
// Bandeaux d'orientation du module AVC (scanner)
const CT_URGENCY = {
  Hemorrhage: ["danger", "🚨 Hémorragie intracrânienne suspectée — URGENCE : avis neurologique / neurochirurgical immédiat. Faire confirmer par un radiologue."],
  Ischemia: ["warn", "⚠️ AVC ischémique suspecté — URGENCE neurovasculaire : l'heure de début des symptômes est déterminante. Activer la filière AVC sans attendre."],
  Normal: ["info", "ℹ️ Pas de lésion visible sur cette coupe. Un AVC ischémique récent (premières heures) est souvent invisible au scanner : en présence de signes cliniques d'AVC, l'urgence demeure."],
  review: ["warn", "⚠️ Résultat incertain : une lésion ne peut pas être écartée. Relecture par un radiologue nécessaire ; en présence de signes cliniques d'AVC, l'urgence demeure."],
};

const S = {}; // état de chaque module : { session, meta, segSession, segMeta, segLoading, segUnavailable, loading, error }
for (const k of Object.keys(MODES)) S[k] = {};
let mode = "irm", sourceImage = null, last = null, seg = null;
const PROTO = { irm: { file: "protocols/tumeur.json", data: null }, ct: { file: "protocols/avc.json", data: null } };
let protoKey = null, caseClosedAt = null, confirmPending = false, gateBypass = false;
// Contrôle du type d'examen (IRM / scanner), exécuté avant toute analyse
const GATE = { session: null, meta: null, loading: null, unavailable: false };
const MODE_OF = { MRI: "irm", CT: "ct" };
const MODE_NAME = { irm: "une IRM", ct: "un scanner" };
const TAB_NAME = { irm: "🧠 IRM · Tumeurs", ct: "⚡ Scanner · AVC" };
const EXAM_FULL = { irm: "une IRM cérébrale", ct: "un scanner cérébral" };
const pctTxt = (x) => `${(Math.floor(x * 1000) / 10).toLocaleString("fr-FR")} %`;
const M = () => MODES[mode];
const ST = () => S[mode];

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

function setStatus(text, cls = "") {
  const s = $("model-status");
  s.textContent = text;
  s.className = `status ${cls}`;
}

async function loadModel(m) {
  const st = S[m], cfg = MODES[m];
  if (st.session || st.loading) return st.loading;
  st.loading = (async () => {
    try {
      st.meta = await fetchJSON(cfg.meta);
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      const v = st.meta.version || st.meta.healthy_threshold || "1";
      const bytes = await fetchWithProgress(`${cfg.onnx}?v=${encodeURIComponent(v)}`, (p) => {
        if (mode === m) {
          setStatus(`Chargement du modèle… ${Math.round(p * 100)} %`);
          $("model-bar").style.width = `${p * 100}%`;
          $("model-progress").classList.remove("done");
        }
      });
      if (mode === m) setStatus("Initialisation…");
      st.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      st.error = null;
    } catch (e) {
      console.warn(e);
      st.error = cfg.unavailable;
    } finally {
      st.loading = null;
      if (mode === m) refreshModeUI();
    }
  })();
  return st.loading;
}

function loadGate() {
  if (GATE.session || GATE.unavailable) return Promise.resolve(GATE.session);
  if (GATE.loading) return GATE.loading;
  GATE.loading = (async () => {
    try {
      GATE.meta = await fetchJSON("model/modality_meta.json");
      const bytes = await fetchWithProgress(`model/modality.onnx?v=${encodeURIComponent(GATE.meta.version || "1")}`, () => {});
      GATE.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    } catch (e) {
      console.warn("Contrôle du type d'examen indisponible :", e.message);
      GATE.unavailable = true;
    } finally {
      GATE.loading = null;
    }
    return GATE.session;
  })();
  return GATE.loading;
}

/** Renvoie { mode, conf } : type d'examen reconnu par le contrôle, ou null s'il est indisponible. */
async function checkModality(pix) {
  const g = await loadGate();
  if (!g) return null;
  const S = GATE.meta.input_size;
  const x = preprocess(pix.data, pix.width, pix.height, S, GATE.meta.mean, GATE.meta.std);
  const out = await g.run({ input: new ort.Tensor("float32", x, [1, 3, S, S]) });
  const p = softmax(out.logits.data);
  const i = p[0] >= p[1] ? 0 : 1;
  return { mode: MODE_OF[GATE.meta.classes[i]], conf: p[i] };
}

function showSwitchNotice(target, conf) {
  const d = document.createElement("div");
  d.className = "notice error";
  const t = document.createElement("p");
  t.style.margin = "0 0 0.6rem";
  t.textContent = `Cette image ressemble à ${MODE_NAME[target]} (contrôle du type d'examen : ${(conf * 100).toFixed(1)} %), ` +
    `alors que l'onglet actif analyse ${MODE_NAME[mode]}. Aucun diagnostic n'a été produit : un modèle ne doit pas analyser un examen pour lequel il n'a pas été entraîné.`;
  const b = document.createElement("button");
  b.className = "secondary";
  b.type = "button";
  b.textContent = `Analyser dans l'onglet ${TAB_NAME[target]}`;
  b.addEventListener("click", async () => {
    b.disabled = true;
    switchMode(target);
    await loadModel(target);
    if (S[target].session) analyze();
  });
  // Le clinicien reste maître : il peut confirmer le type d'examen et forcer l'analyse
  const f = document.createElement("button");
  f.className = "secondary";
  f.type = "button";
  f.style.marginLeft = "0.5rem";
  f.textContent = `Je confirme : c'est ${MODE_NAME[mode]}, analyser ici`;
  f.addEventListener("click", () => { gateBypass = true; analyze(); });
  d.append(t, b, f);
  $("notices").appendChild(d);
}

function loadSegModel() {
  const st = ST(), cfg = M();
  if (st.segSession || st.segUnavailable) return Promise.resolve(st.segSession);
  if (st.segLoading) return st.segLoading;
  st.segLoading = (async () => {
    try {
      st.segMeta = await fetchJSON(cfg.segMeta);
      const bytes = await fetchWithProgress(`${cfg.segOnnx}?v=${encodeURIComponent(st.segMeta.version || "1")}`, (p) => {
        $("seg-status").textContent = `Chargement du module de délimitation… ${Math.round(p * 100)} %`;
      });
      st.segSession = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      return st.segSession;
    } catch (e) {
      console.warn("Module de délimitation indisponible :", e.message);
      st.segUnavailable = true;
      return null;
    } finally {
      st.segLoading = null;
    }
  })();
  return st.segLoading;
}

// ---------- Changement de module ----------
function refreshModeUI() {
  const st = ST(), cfg = M();
  document.querySelectorAll(".mode").forEach((b) => {
    const on = b.dataset.mode === mode;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", String(on));
  });
  $("subtitle").textContent = cfg.subtitle;
  $("drop-title").textContent = cfg.dropTitle;
  $("seg-title").textContent = cfg.segTitle;
  $("seg-tag").textContent = cfg.segTag;
  $("seg-desc").textContent = cfg.segDesc;
  if (st.session) {
    setStatus("Modèle prêt — l'analyse se fait entièrement sur votre appareil.");
    $("model-progress").classList.add("done");
    const archName = { efficientnet_v2_s: "EfficientNetV2-S", resnet50: "ResNet-50" }[st.meta.arch] || st.meta.arch;
    if (archName) $("arch-name").textContent = archName;
  } else if (st.error) {
    setStatus(st.error, "error");
    $("model-progress").classList.add("done");
  } else {
    setStatus("Chargement du modèle…");
  }
  updateButton();
}

function switchMode(m) {
  if (m === mode || !MODES[m]) return;
  mode = m;
  last = null; seg = null;
  $("results").hidden = true;
  $("protocol").hidden = true;
  $("notices").innerHTML = "";
  if (sourceImage) drawPreview();
  refreshModeUI();
  loadModel(m);
}

// ---------- Image ----------
function updateButton() {
  $("analyze").disabled = !(ST().session && sourceImage);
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
    $("protocol").hidden = true;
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
  return filterComponents(mask, w, h); // ignore les petits fragments isolés (bruit)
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

  // Contour de la lésion (modules 2 et 3)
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
        else { o[p] *= 0.75; o[p + 1] = o[p + 1] * 0.75 + 64; o[p + 2] = o[p + 2] * 0.75 + 30; }
      }
    }
    ctx.putImageData(overlay, 0, 0);
  }
}

// ---------- Inférence ----------
async function analyze() {
  const btn = $("analyze");
  const st = ST(), m = mode;
  btn.disabled = true;
  btn.textContent = "Analyse en cours…";
  $("notices").innerHTML = "";
  seg = null;
  try {
    const pix = getPixels(sourceImage);
    const { data, width, height } = pix;
    const forced = gateBypass;
    gateBypass = false;
    const gate = await checkModality(pix);
    if (m !== mode) return;
    let gateWarning = null;
    if (forced && gate && gate.mode !== m) {
      gateWarning = `Analyse forcée par l'utilisateur : le contrôle du type d'examen indiquait ${MODE_NAME[gate.mode]} (${(gate.conf * 100).toFixed(1)} %). Interprétez le résultat avec prudence.`;
    } else if (gate && gate.mode !== m && gate.conf >= 0.8) {
      $("results").hidden = true;
      $("protocol").hidden = true;
      showSwitchNotice(gate.mode, gate.conf);
      return;
    }
    if (!gateWarning && gate && gate.conf < (GATE.meta.min_confidence ?? 0.9)) {
      gateWarning = `Type d'examen non reconnu avec certitude (${(gate.conf * 100).toFixed(0)} %) : vérifiez qu'il s'agit bien d'${EXAM_FULL[m]}.`;
    }
    const size = st.meta.input_size;
    const input = preprocess(data, width, height, size, st.meta.mean, st.meta.std);
    const t0 = performance.now();
    const out = await st.session.run({ input: new ort.Tensor("float32", input, [1, 3, size, size]) });
    const ms = performance.now() - t0;
    if (m !== mode) return; // l'utilisateur a changé de module pendant le calcul
    const probs = softmax(out.logits.data);
    const camDims = out.cam.dims; // [1, K, h, w]
    last = { probs, cam: out.cam.data, camShape: [camDims[2], camDims[3]] };
    const suspect = renderResults(probs, ms, colorfulness(data));
    if (gateWarning) showNotice(gateWarning, "warn");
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
  $("seg-section").hidden = false;
  $("seg-metrics").hidden = true;
  $("seg-controls").hidden = true;
  $("cam-toggle").checked = true; // Grad-CAM visible tant qu'aucun contour n'est tracé
  if (!suspect) {
    $("seg-status").textContent = M().noLesion;
    return;
  }
  $("seg-status").textContent = "Chargement du module de délimitation…";
  const s = await loadSegModel();
  const segMeta = ST().segMeta;
  if (!s) {
    $("seg-status").textContent = "Module de délimitation non disponible sur ce site.";
    return;
  }
  if (!$("fov").dataset.touched) $("fov").value = segMeta.default_fov_mm || 250;
  const Sz = segMeta.input_size;
  const x = preprocess(pix.data, pix.width, pix.height, Sz, segMeta.mean, segMeta.std);
  const out = await s.run({ input: new ort.Tensor("float32", x, [1, 3, Sz, Sz]) });
  const prob = out.prob.data;
  const thr = segMeta.threshold ?? 0.5;
  const W = pix.width, H = pix.height;
  const scale = Math.min(1, 1024 / Math.max(W, H)); // limite le calcul pour les très grandes images
  const w = Math.round(W * scale), h = Math.round(H * scale);
  const mask = upsampleMask(prob, Sz, w, h, thr);
  const { count } = maskContour(mask, w, h);                       // surface : toutes les lésions
  const main = filterComponents(Uint8Array.from(mask), w, h, 1.0, 0); // diamètre : lésion principale
  const { contour } = maskContour(main, w, h);
  seg = { prob, S: Sz, thr, count, contour, w, h, W, H, head: headFraction(pix.data) };
  if (count === 0) {
    $("seg-status").textContent = `Le module n'a pas délimité de zone nette sur cette coupe. Cela n'exclut pas une ${mode === "ct" ? "lésion" : "tumeur"}.`;
    drawPreview();
    return;
  }
  $("seg-status").textContent = "";
  // Contour disponible : on masque Grad-CAM par défaut pour éviter de confondre
  // « ce qui a influencé le diagnostic » et « où se trouve la lésion ».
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

function label(name) { return M().labels[name] || name; }

function setUrgency(kind, text) {
  const u = $("urgency");
  if (!text) { u.hidden = true; return; }
  u.className = `urgency ${kind}`;
  u.textContent = text;
  u.hidden = false;
}

/** Affiche le résultat ; renvoie true si une lésion est suspectée (délimitation à lancer). */
function renderResults(probs, ms, color) {
  const meta = ST().meta, cfg = M();
  const classes = meta.classes;
  const negative = meta.negative_class || cfg.negative;
  const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const [pTop, iTop] = order[0];

  const healthyThreshold = Number(meta.healthy_threshold ?? DEFAULT_HEALTHY_THRESHOLD);
  const uncertainHealthy = classes[iTop] === negative && pTop < healthyThreshold;
  $("pred-label").style.color = uncertainHealthy ? "#f2b84b" : "";
  $("pred-conf").style.color = uncertainHealthy ? "#f2b84b" : "";

  if (uncertainHealthy) {
    $("pred-label").textContent = "⚠️ À revoir par un radiologue";
    $("pred-sub").textContent = cfg.reviewSub;
  } else {
    $("pred-label").textContent = label(classes[iTop]);
    $("pred-sub").textContent = classes[iTop];
  }
  $("pred-conf").textContent = `${(pTop * 100).toFixed(1)} %`;
  $("timing").textContent = `Inférence locale : ${ms.toFixed(0)} ms`;

  if (mode === "ct") {
    const key = uncertainHealthy ? "review" : classes[iTop];
    const [kind, text] = CT_URGENCY[key] || [];
    setUrgency(kind, text);
    renderProtocol(key);
  } else {
    setUrgency(null, null);
    renderProtocol(uncertainHealthy ? "review" : classes[iTop]);
  }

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
    showNotice(`Règle de sécurité : « ${label(negative)} » n'est annoncé que si sa probabilité atteint ${pctTxt(healthyThreshold)}. Ici, elle est de ${(pTop * 100).toFixed(1)} % : une lésion ne peut pas être écartée. Faites relire l'examen par un radiologue.`, "warn");
  }
  if (color > COLOR_THRESHOLD) {
    showNotice("Cette image est en couleur : elle ne ressemble pas à un examen d'imagerie cérébrale. Le modèle classe n'importe quelle image dans l'une de ses catégories ; ce résultat n'a probablement aucun sens.", "warn");
  }
  if (pTop < LOW_CONFIDENCE || normalizedEntropy(probs) > 0.6) {
    showNotice("Confiance faible : le modèle hésite entre plusieurs classes. Ne tirez aucune conclusion de ce résultat.", "warn");
  }
  if (mode === "ct") {
    showNotice("Une seule coupe est analysée : une lésion présente sur d'autres coupes du scanner peut être manquée. Examinez l'ensemble des coupes.", "info");
  }

  $("results").hidden = false;
  drawPreview();
  return classes[iTop] !== negative || uncertainHealthy;
}

// ---------- Conduite à tenir + fiche de suivi (module AVC) ----------
const pad = (n) => String(n).padStart(2, "0");
const localNow = () => { const d = new Date(); return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`; };
const fmtDur = (min) => `${Math.floor(min / 60)} h ${pad(Math.round(min % 60))}`;

function checklistItem(step, srcNames) {
  const li = document.createElement("li");
  const lab = document.createElement("label");
  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.addEventListener("change", () => li.classList.toggle("done", cb.checked));
  const span = document.createElement("span");
  span.textContent = step.texte + " ";
  const src = document.createElement("span");
  src.className = "src";
  src.textContent = srcNames[step.source] ? `[${step.source}]` : "";
  span.appendChild(src);
  lab.append(cb, span);
  li.appendChild(lab);
  return li;
}

let ctDecisionsHTML = null; // options d'origine (module AVC), conservées pour y revenir
async function renderProtocol(key) {
  const m = mode, slot = PROTO[m];
  try {
    slot.data = slot.data || await fetchJSON(slot.file);
  } catch (e) {
    console.warn("Fiches « conduite à tenir » indisponibles :", e.message);
    if (m === mode) $("protocol").hidden = true;
    return;
  }
  if (m !== mode) return; // l'utilisateur a changé d'onglet entre-temps
  protoKey = key;
  const P = slot.data;
  const neg = MODES[m].negative;
  const base = P.resultats[key === "review" ? neg : key];
  if (!base) { $("protocol").hidden = true; return; }
  if (m === "irm") {
    const text = key === "review" ? P.incertain?.bandeau : base.bandeau;
    setUrgency(key === "review" ? "warn" : (base.niveau || "info"), text || null);
  }
  document.body.dataset.mode = m;
  $("case-scan-label").textContent = m === "irm" ? "Analyse de l'IRM" : "Analyse du scanner";
  const sel = $("case-decision");
  if (ctDecisionsHTML === null) ctDecisionsHTML = sel.innerHTML;
  if (!caseClosedAt) {
    const wanted = P.fiche?.decisions
      ? `<option value="">— à renseigner —</option>` + P.fiche.decisions.map((d) => `<option>${d.replace(/[<>&]/g, "")}</option>`).join("")
      : ctDecisionsHTML;
    if (sel.dataset.mode !== m) { sel.innerHTML = wanted; sel.dataset.mode = m; }
  }
  $("proto-title").textContent = "Conduite à tenir — repères issus des recommandations";
  const valid = P.statut === "validé" || P.statut === "valide";
  const st = $("proto-status");
  st.className = `proto-status ${valid ? "valid" : "draft"}`;
  st.textContent = valid ? `Validé par ${P.valide_par || "—"} (${P.date_validation || "—"})` : `BROUILLON v${P.version} — non validé par l'équipe médicale`;
  $("proto-warning").textContent = P.avertissement;
  const names = Object.fromEntries(Object.entries(P.sources).map(([k, v]) => [k, v.nom]));
  const common = $("proto-common");
  common.innerHTML = "";
  P.commun.forEach((stp) => common.appendChild(checklistItem(stp, names)));
  $("proto-specific-title").textContent = key === "review"
    ? (P.incertain?.titre || "Résultat incertain : traiter comme une suspicion d'AVC tant qu'une lésion n'est pas exclue")
    : base.titre;
  const spec = $("proto-specific");
  spec.innerHTML = "";
  base.etapes.forEach((stp) => spec.appendChild(checklistItem(stp, names)));
  const srcBox = $("proto-sources");
  srcBox.innerHTML = "";
  Object.entries(P.sources).forEach(([k, v], i) => {
    if (i) srcBox.append(" · ");
    if (v.url) {
      const a = document.createElement("a");
      a.href = v.url; a.target = "_blank"; a.rel = "noopener";
      a.textContent = `[${k}] ${v.nom}`;
      srcBox.appendChild(a);
    } else {
      srcBox.append(`[${k}] ${v.nom}`);
    }
  });
  if (!$("case-scan").value) $("case-scan").value = localNow();
  $("protocol").hidden = false;
  updateDelay();
}

function updateDelay() {
  const box = $("case-delay");
  if (mode === "irm") {
    const next = $("case-next").value ? new Date(`${$("case-next").value}T00:00`) : null;
    const scanT = $("case-scan").value ? new Date($("case-scan").value) : null;
    const parts = [];
    let cls = "ok";
    if (next) {
      const today = new Date(); today.setHours(0, 0, 0, 0);
      const days = Math.round((next - today) / 86400000);
      if (scanT && next < new Date(scanT.getFullYear(), scanT.getMonth(), scanT.getDate())) { cls = "warn"; parts.push("⚠️ La prochaine étape est datée avant l'IRM : vérifiez la date."); }
      else if (days > 0) parts.push(`Prochaine étape dans ${days} jour${days > 1 ? "s" : ""} (${next.toLocaleDateString("fr-FR")}).`);
      else if (days === 0) parts.push("Prochaine étape prévue aujourd'hui.");
      else if (!caseClosedAt) { cls = "warn"; parts.push(`⚠️ Date de la prochaine étape dépassée de ${-days} jour${-days > 1 ? "s" : ""} : vérifiez que le patient a bien été vu.`); }
    } else if (!caseClosedAt) {
      parts.push("Notez la date de la prochaine étape (réunion de concertation, consultation, IRM de contrôle) pour que le patient ne soit pas perdu de vue.");
      cls = "warn";
    }
    box.className = `case-delay ${cls}`;
    box.textContent = parts.join(" ");
    box.hidden = parts.length === 0;
    return;
  }
  const onset = $("case-onset").value ? new Date($("case-onset").value) : null;
  const arrival = $("case-arrival").value ? new Date($("case-arrival").value) : null;
  const scan = $("case-scan").value ? new Date($("case-scan").value) : null;
  const ref = caseClosedAt || new Date();
  const parts = [];
  let cls = "ok";
  const now = new Date();
  if (onset && onset > now) { cls = "warn"; parts.push("⚠️ L'heure de début des symptômes est dans le futur : vérifiez-la."); }
  if (onset && arrival && onset > arrival) { cls = "warn"; parts.push("⚠️ Le début des symptômes est postérieur à l'arrivée aux urgences : vérifiez les heures (AVC survenu à l'hôpital ?)."); }
  if (arrival && scan && scan < arrival) { cls = "warn"; parts.push("⚠️ L'heure du scanner est antérieure à l'arrivée aux urgences : vérifiez les heures."); }
  if (arrival && scan && scan >= arrival) parts.push(`Délai arrivée → scanner : ${fmtDur((scan - arrival) / 60000)}.`);
  if (onset && ref >= onset) {
    const min = (ref - onset) / 60000;
    parts.push(`Temps écoulé depuis le début des symptômes : ${fmtDur(min)}.`);
    if (protoKey && protoKey !== "Hemorrhage") {
      if (min <= 270 && cls === "ok") parts.push(`Dans la fenêtre standard de thrombolyse de 4 h 30 (si le patient est éligible) : il reste ${fmtDur(270 - min)}.`);
      else if (min <= 270) parts.push(`Dans la fenêtre de 4 h 30 (si les heures sont exactes) : il reste ${fmtDur(270 - min)}.`);
      else if (min <= 540) { cls = "warn"; parts.push("Au-delà de 4 h 30 : thrombolyse seulement chez certains patients, sur critères d'imagerie avancée (jusqu'à 9 h)."); }
      else { cls = "late"; parts.push("Au-delà de 9 h : hors des fenêtres de thrombolyse citées. Avis neurologique pour les autres options (thrombectomie selon l'imagerie et le centre)."); }
    }
  }
  box.className = `case-delay ${cls}`;
  box.textContent = parts.join(" ");
  box.hidden = parts.length === 0;
}

function closeCase() {
  const msg = $("case-closed");
  if (!$("case-decision").value) {
    msg.hidden = false;
    msg.textContent = "Renseignez l'orientation / décision avant de clôturer le cas.";
    return;
  }
  const ruledOut = PROTO[mode].data?.fiche?.decision_ecartee || "Autre diagnostic";
  if ($("case-decision").value.startsWith(ruledOut) && protoKey && protoKey !== MODES[mode].negative && !confirmPending) {
    confirmPending = true;
    msg.hidden = false;
    msg.textContent = `⚠️ L'outil suggère une lésion possible alors que la décision indique « ${mode === "irm" ? "tumeur écartée" : "AVC écarté"} ». Si c'est bien la décision médicale, cliquez de nouveau sur « Clôturer le cas » pour confirmer.`;
    return;
  }
  caseClosedAt = new Date();
  ["case-id", "case-onset", "case-arrival", "case-scan", "case-next", "case-decision", "case-notes"].forEach((id) => { $(id).disabled = true; });
  $("case-close").disabled = true;
  msg.hidden = false;
  msg.textContent = `Cas clôturé le ${caseClosedAt.toLocaleString("fr-FR")} — décision : ${$("case-decision").value}. Imprimez la fiche pour l'archiver. Pour un nouveau patient, rechargez la page.`;
  updateDelay();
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
document.querySelectorAll(".mode").forEach((b) => b.addEventListener("click", () => switchMode(b.dataset.mode)));
["case-onset", "case-arrival", "case-scan", "case-next"].forEach((id) => $(id).addEventListener("input", updateDelay));
$("case-print").addEventListener("click", () => window.print());
$("case-close").addEventListener("click", closeCase);
$("case-decision").addEventListener("change", () => { confirmPending = false; $("case-closed").hidden = true; });
setInterval(() => { if (!$("protocol").hidden && !caseClosedAt) updateDelay(); }, 30000);
window.addEventListener("resize", () => sourceImage && drawPreview());

// Ouverture directe sur un module : …/#scanner ou …/#irm
if (/scanner|ct|avc/i.test(location.hash)) mode = "ct";
refreshModeUI();
loadModel(mode);
loadGate();
