// Fonctions de calcul pures (sans DOM) — testables sous Node.

/**
 * Redimensionnement bilinéaire identique à OpenCV INTER_LINEAR
 * (utilisé par albumentations.Resize pendant l'entraînement),
 * puis normalisation ImageNet. Renvoie un Float32Array au format CHW.
 * @param {Uint8ClampedArray} rgba pixels RGBA source
 */
export function preprocess(rgba, sw, sh, size, mean, std) {
  const out = new Float32Array(3 * size * size);
  const plane = size * size;
  const sx = sw / size, sy = sh / size;
  const xs0 = new Int32Array(size), xs1 = new Int32Array(size), wx = new Float32Array(size);
  for (let dx = 0; dx < size; dx++) {
    let f = (dx + 0.5) * sx - 0.5;
    let x = Math.floor(f); f -= x;
    if (x < 0) { x = 0; f = 0; }
    if (x >= sw - 1) { x = sw - 1; f = 0; }
    xs0[dx] = x; xs1[dx] = Math.min(x + 1, sw - 1); wx[dx] = f;
  }
  for (let dy = 0; dy < size; dy++) {
    let f = (dy + 0.5) * sy - 0.5;
    let y = Math.floor(f); f -= y;
    if (y < 0) { y = 0; f = 0; }
    if (y >= sh - 1) { y = sh - 1; f = 0; }
    const y1 = Math.min(y + 1, sh - 1);
    const r0 = y * sw, r1 = y1 * sw;
    for (let dx = 0; dx < size; dx++) {
      const a = (r0 + xs0[dx]) * 4, b = (r0 + xs1[dx]) * 4;
      const c = (r1 + xs0[dx]) * 4, d = (r1 + xs1[dx]) * 4;
      const fx = wx[dx];
      const o = dy * size + dx;
      for (let ch = 0; ch < 3; ch++) {
        const top = rgba[a + ch] * (1 - fx) + rgba[b + ch] * fx;
        const bot = rgba[c + ch] * (1 - fx) + rgba[d + ch] * fx;
        const v = Math.round(top * (1 - f) + bot * f); // sortie uint8 comme OpenCV
        out[ch * plane + o] = (v / 255 - mean[ch]) / std[ch];
      }
    }
  }
  return out;
}

export function softmax(logits) {
  const m = Math.max(...logits);
  const e = Array.from(logits, (v) => Math.exp(v - m));
  const s = e.reduce((p, q) => p + q, 0);
  return e.map((v) => v / s);
}

/** Entropie normalisée (0 = certitude, 1 = hésitation maximale). */
export function normalizedEntropy(p) {
  const h = -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0);
  return h / Math.log(p.length);
}

/**
 * Mesure la « couleur » d'une image (0 = niveaux de gris).
 * Une IRM est en niveaux de gris : une image très colorée n'est
 * probablement pas une IRM et le résultat n'aurait aucun sens.
 */
export function colorfulness(rgba) {
  let s = 0, n = 0;
  const step = Math.max(4, Math.floor(rgba.length / 4 / 50000) * 4);
  for (let i = 0; i < rgba.length; i += step) {
    const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
    s += Math.max(r, g, b) - Math.min(r, g, b);
    n++;
  }
  return s / n / 255;
}

/** Normalise une carte CAM (Float32Array h*w) dans [0, 1]. */
export function normalizeCam(cam) {
  let mx = 0;
  for (const v of cam) if (v > mx) mx = v;
  return Float32Array.from(cam, (v) => (mx > 0 ? v / mx : 0));
}

/** Palette type « turbo » simplifiée : t in [0,1] -> [r,g,b]. */
export function colormap(t) {
  const stops = [
    [0.0, [48, 18, 59]], [0.25, [40, 140, 250]], [0.5, [30, 220, 140]],
    [0.75, [250, 190, 40]], [1.0, [220, 30, 20]],
  ];
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const [t0, c0] = stops[i - 1], [t1, c1] = stops[i];
      const u = (t - t0) / (t1 - t0);
      return c0.map((v, k) => Math.round(v + (c1[k] - v) * u));
    }
  }
  return stops[stops.length - 1][1];
}

/**
 * Masque binaire (Uint8Array w*h) -> nombre de pixels et points du contour
 * (pixels du masque ayant au moins un voisin hors masque).
 */
export function maskContour(mask, w, h) {
  let count = 0;
  const pts = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!mask[i]) continue;
      count++;
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1 ||
          !mask[i - 1] || !mask[i + 1] || !mask[i - w] || !mask[i + w]) pts.push(x, y);
    }
  }
  return { count, contour: Int32Array.from(pts) };
}

/**
 * Plus grand diamètre (distance maximale entre deux points du contour),
 * en unités physiques : sx, sy = taille d'un pixel en x et en y.
 */
export function maxDiameter(contour, sx, sy) {
  const n = contour.length / 2;
  const step = Math.max(1, Math.floor(n / 1500)); // limite le calcul pour les grands contours
  let best = 0;
  for (let i = 0; i < n; i += step) {
    const xi = contour[2 * i] * sx, yi = contour[2 * i + 1] * sy;
    for (let j = i + step; j < n; j += step) {
      const dx = contour[2 * j] * sx - xi, dy = contour[2 * j + 1] * sy - yi;
      const d = dx * dx + dy * dy;
      if (d > best) best = d;
    }
  }
  return Math.sqrt(best);
}

/** Part de l'image occupée par la tête (pixels plus clairs que 10 % du maximum). */
export function headFraction(rgba) {
  let mx = 0;
  for (let i = 0; i < rgba.length; i += 4) mx = Math.max(mx, rgba[i]);
  const t = mx * 0.1;
  let n = 0, tot = 0;
  for (let i = 0; i < rgba.length; i += 4) { tot++; if (rgba[i] > t) n++; }
  return n / Math.max(tot, 1);
}

/**
 * Supprime les fragments isolés du masque (bruit) : on garde les zones connexes
 * d'au moins max(absMinFrac × image, relMin × plus grande zone). Modifie et renvoie le masque.
 */
export function filterComponents(mask, w, h, relMin = 0.1, absMinFrac = 0.0002) {
  const label = new Int32Array(w * h);
  const sizes = [0];
  const stack = new Int32Array(w * h);
  let cur = 0;
  for (let i = 0; i < w * h; i++) {
    if (!mask[i] || label[i]) continue;
    cur++;
    let top = 0, n = 0;
    stack[top++] = i; label[i] = cur;
    while (top) {
      const j = stack[--top]; n++;
      const x = j % w, y = (j - x) / w;
      if (x > 0 && mask[j - 1] && !label[j - 1]) { label[j - 1] = cur; stack[top++] = j - 1; }
      if (x < w - 1 && mask[j + 1] && !label[j + 1]) { label[j + 1] = cur; stack[top++] = j + 1; }
      if (y > 0 && mask[j - w] && !label[j - w]) { label[j - w] = cur; stack[top++] = j - w; }
      if (y < h - 1 && mask[j + w] && !label[j + w]) { label[j + w] = cur; stack[top++] = j + w; }
    }
    sizes.push(n);
  }
  if (cur === 0) return mask;
  const largest = Math.max(...sizes);
  const minSize = Math.max(absMinFrac * w * h, relMin * largest);
  for (let i = 0; i < w * h; i++) if (mask[i] && sizes[label[i]] < minSize) mask[i] = 0;
  return mask;
}
