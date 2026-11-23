"""Entraînement amélioré — classification de tumeurs cérébrales sur IRM.

Pensé pour Google Colab (GPU) et le jeu de données Kaggle « Brain Tumor MRI
Dataset » (dossiers Training/ et Testing/, sous-dossiers glioma, meningioma,
notumor, pituitary). Fonctionne avec tout dossier organisé par classe.

Ce qui change par rapport à un entraînement « standard » :
  * Déduplication : ce jeu de données contient des images en double, y compris
    ENTRE Training et Testing. Sans nettoyage, la précision de test est gonflée.
  * Validation stratifiée séparée du test (le test ne sert qu'une fois, à la fin).
  * Backbone pré-entraîné ImageNet, AdamW, warmup + cosinus, label smoothing,
    précision mixte, arrêt anticipé sur le F1 macro.
  * Rapport clinique : sensibilité / spécificité par classe, matrice de confusion,
    TTA (miroir horizontal).
  * L'ordre des classes est enregistré DANS le checkpoint (fini les inversions).

Usage (Colab) :
    !pip install albumentations onnx onnxruntime onnxscript
    !python training/train.py --data /content/brain-tumor-mri --arch efficientnet_v2_s --epochs 30
    !python training/export_onnx.py --ckpt runs/best.pth --out public/model/brain_tumor.onnx
"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from model_def import SUPPORTED_ARCHS, build_model

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
DISPLAY = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary",
           "notumor": "No Tumor", "no_tumor": "No Tumor", "no tumor": "No Tumor"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------- données
def list_images(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    items = []
    for ci, c in enumerate(classes):
        for dp, _, fs in os.walk(os.path.join(root, c)):
            items += [(os.path.join(dp, f), ci) for f in sorted(fs) if f.lower().endswith(IMG_EXT)]
    return classes, items


def dhash(path, size=16):
    """Empreinte perceptuelle (difference hash) : identique pour les doublons,
    même ré-encodés ou redimensionnés."""
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel()).tobytes()


def deduplicate(train, test):
    print("Calcul des empreintes pour la déduplication…")
    test_hashes = {dhash(p) for p, _ in test}
    seen, kept, n_dup_test, n_dup_train, conflicts = {}, [], 0, 0, 0
    for p, y in train:
        h = dhash(p)
        if h in test_hashes:
            n_dup_test += 1
            continue
        if h in seen:
            n_dup_train += 1
            conflicts += seen[h] != y
            continue
        seen[h] = y
        kept.append((p, y))
    # doublons internes au test
    tseen, test_kept = set(), []
    for p, y in test:
        h = dhash(p)
        if h not in tseen:
            tseen.add(h)
            test_kept.append((p, y))
    print(f"  retirés du train : {n_dup_test} présents dans le test, {n_dup_train} doublons internes "
          f"({conflicts} avec étiquettes contradictoires) ; test : {len(test) - len(test_kept)} doublons")
    return kept, test_kept


def stratified_split(items, val_frac, seed):
    by = defaultdict(list)
    for it in items:
        by[it[1]].append(it)
    rng = random.Random(seed)
    tr, va = [], []
    for y, lst in by.items():
        rng.shuffle(lst)
        k = max(1, int(round(len(lst) * val_frac)))
        va += lst[:k]
        tr += lst[k:]
    return tr, va


class MRIDataset(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = np.array(Image.open(p).convert("RGB"))
        return self.tf(image=img)["image"], y


def transforms(size):
    train = A.Compose([
        A.RandomResizedCrop(size=(size, size), scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        A.HorizontalFlip(p=0.5),
        A.Affine(rotate=(-15, 15), translate_percent=(-0.05, 0.05), scale=(0.9, 1.1),
                 border_mode=cv2.BORDER_CONSTANT, p=0.7),
        A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
        A.RandomGamma(p=0.3),
        A.CLAHE(p=0.15),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])
    # Doit rester identique à l'inférence (app web / Streamlit)
    val = A.Compose([A.Resize(size, size), A.Normalize(mean=MEAN, std=STD), ToTensorV2()])
    return train, val


# ----------------------------------------------------------------- métriques
def metrics(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    tp = np.diag(cm).astype(float)
    fn = cm.sum(1) - tp
    fp = cm.sum(0) - tp
    tn = cm.sum() - tp - fn - fp
    sens = tp / np.maximum(tp + fn, 1)
    spec = tn / np.maximum(tn + fp, 1)
    prec = tp / np.maximum(tp + fp, 1)
    f1 = 2 * prec * sens / np.maximum(prec + sens, 1e-9)
    return {"accuracy": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean()),
            "sensitivity": sens.tolist(), "specificity": spec.tolist(), "f1": f1.tolist(),
            "confusion_matrix": cm.tolist()}


@torch.no_grad()
def predict(model, loader, device, tta=False):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            prob = model(x).float().softmax(1)
            if tta:
                prob = (prob + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        ys += y.tolist()
        ps.append(prob.cpu())
    return np.array(ys), torch.cat(ps).numpy()


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Dossier contenant Training/ et Testing/ (ou --test-dir)")
    ap.add_argument("--train-dir", default="Training")
    ap.add_argument("--test-dir", default="Testing")
    ap.add_argument("--arch", default="efficientnet_v2_s", choices=SUPPORTED_ARCHS)
    ap.add_argument("--img-size", type=int, default=None, help="224 (resnet50) / 384 (efficientnet_v2_s) par défaut")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--max-per-class", type=int, default=None, help="(tests rapides)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    size = args.img_size or (384 if args.arch == "efficientnet_v2_s" else 224)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    folders, train_items = list_images(os.path.join(args.data, args.train_dir))
    test_folders, test_items = list_images(os.path.join(args.data, args.test_dir))
    assert folders == test_folders, f"Classes différentes : {folders} vs {test_folders}"
    if args.max_per_class:
        cap = lambda L: [it for c in range(len(folders)) for it in [i for i in L if i[1] == c][: args.max_per_class]]
        train_items, test_items = cap(train_items), cap(test_items)
    classes = [DISPLAY.get(f.lower(), f) for f in folders]
    print(f"Classes (ordre des sorties) : {classes}")

    if not args.no_dedup:
        train_items, test_items = deduplicate(train_items, test_items)
    tr_items, va_items = stratified_split(train_items, args.val_frac, args.seed)
    print(f"train={len(tr_items)}  val={len(va_items)}  test={len(test_items)}  "
          f"répartition train={dict(sorted(Counter(y for _, y in tr_items).items()))}")

    tf_train, tf_val = transforms(size)
    counts = Counter(y for _, y in tr_items)
    weights = [1.0 / counts[y] for _, y in tr_items]  # rééquilibrage des classes
    pin = device.type == "cuda"
    dl_tr = DataLoader(MRIDataset(tr_items, tf_train), batch_size=args.bs, num_workers=args.workers,
                       sampler=WeightedRandomSampler(weights, len(weights), replacement=True),
                       pin_memory=pin, drop_last=True, persistent_workers=args.workers > 0)
    dl_va = DataLoader(MRIDataset(va_items, tf_val), batch_size=args.bs * 2, num_workers=args.workers, pin_memory=pin)
    dl_te = DataLoader(MRIDataset(test_items, tf_val), batch_size=args.bs * 2, num_workers=args.workers, pin_memory=pin)

    model = build_model(args.arch, len(classes), pretrained=not args.no_pretrained).to(device)
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * len(dl_tr)
    warm = len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_f1, bad, history = -1.0, 0, []
    ckpt_path = os.path.join(args.out, "best.pth")
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y); n += len(y)
        yv, pv = predict(model, dl_va, device)
        m = metrics(yv, pv.argmax(1), len(classes))
        history.append({"epoch": ep, "loss": tot / max(n, 1), **{k: m[k] for k in ("accuracy", "macro_f1")}})
        print(f"[{ep:02d}/{args.epochs}] loss={tot / max(n, 1):.4f}  val_acc={m['accuracy']:.4f}  "
              f"val_F1={m['macro_f1']:.4f}  ({time.time() - t0:.0f}s)")
        if m["macro_f1"] > best_f1:
            best_f1, bad = m["macro_f1"], 0
            torch.save({"arch": args.arch, "classes": classes, "img_size": size,
                        "state_dict": model.state_dict()}, ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                print("Arrêt anticipé.")
                break

    # Évaluation finale, une seule fois, sur le test dédupliqué
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["state_dict"])
    yt, pt = predict(model, dl_te, device, tta=True)
    rep = metrics(yt, pt.argmax(1), len(classes))
    rep["classes"] = classes
    rep["history"] = history
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"\n=== TEST (dédupliqué, TTA) : accuracy={rep['accuracy']:.4f}  F1 macro={rep['macro_f1']:.4f}")
    for i, c in enumerate(classes):
        print(f"  {c:<12} sensibilité={rep['sensitivity'][i]:.3f}  spécificité={rep['specificity'][i]:.3f}")
    print("Matrice de confusion (lignes = vérité) :")
    for c, row in zip(classes, rep["confusion_matrix"]):
        print(f"  {c:<12} {row}")
    print(f"\nCheckpoint : {ckpt_path}\nExport web : python training/export_onnx.py --ckpt {ckpt_path} "
          f"--out public/model/brain_tumor.onnx")


if __name__ == "__main__":
    main()
