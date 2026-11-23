"""Exporte un checkpoint PyTorch vers ONNX pour l'application web (Vercel).

- Sorties : logits + cartes Grad-CAM
- Poids stockés en float16 (taille / 2) puis convertis en float32 à la volée :
  les calculs restent en float32, donc la précision est quasi identique.
- Vérifie la sortie ONNX contre PyTorch, et le Grad-CAM contre l'autograd.

Usage :
    python training/export_onnx.py --ckpt model/brain_tumor_model.pth \
        --out public/model/brain_tumor.onnx \
        --classes Glioma Meningioma Pituitary "No Tumor"
"""
import argparse
import json
import os

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper, TensorProto

from model_def import ModelWithCAM, load_checkpoint


def weights_to_fp16(model_proto: onnx.ModelProto, min_size: int = 1024) -> onnx.ModelProto:
    """Stocke les gros initialiseurs float32 en float16 + nœud Cast -> float32."""
    g = model_proto.graph
    new_inits, cast_nodes = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= min_size:
            name16 = init.name + "__fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name16))
            cast_nodes.append(helper.make_node("Cast", [name16], [init.name], to=TensorProto.FLOAT,
                                               name=init.name + "__cast"))
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = cast_nodes + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    return model_proto


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", nargs="+", default=None,
                    help="Noms des classes DANS L'ORDRE des sorties du modèle")
    ap.add_argument("--fp32", action="store_true", help="Garder les poids en float32")
    args = ap.parse_args()

    model, arch, ck_classes, img_size = load_checkpoint(args.ckpt)
    classes = ck_classes or args.classes
    if not classes:
        raise SystemExit("Indiquez --classes (l'ancien format de checkpoint ne contient pas l'ordre des classes).")
    wrapper = ModelWithCAM(model, arch).eval()

    # 1) Vérifier le Grad-CAM analytique contre l'autograd
    torch.manual_seed(0)
    x = torch.randn(2, 3, img_size, img_size)
    with torch.no_grad():
        ref_logits = model(x)
        logits, cam = wrapper(x)
    assert torch.allclose(ref_logits, logits, atol=1e-4), "logits différents du modèle d'origine"
    feats = wrapper.features(x).detach().requires_grad_(True)
    out = wrapper.fc2(torch.relu(wrapper.fc1(feats.mean(dim=(2, 3)))))
    for c in range(out.shape[1]):
        g, = torch.autograd.grad(out[:, c].sum(), feats, retain_graph=True)
        alpha = g.mean(dim=(2, 3), keepdim=True)
        ref_cam = torch.relu((alpha * feats).sum(1))
        assert torch.allclose(ref_cam, cam[:, c], rtol=1e-3, atol=1e-5), f"Grad-CAM classe {c} incorrect"
    print("✔ Grad-CAM analytique = Grad-CAM autograd")

    # 2) Export ONNX
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = args.out + ".tmp.onnx"
    torch.onnx.export(
        wrapper, torch.randn(1, 3, img_size, img_size), tmp,
        input_names=["input"], output_names=["logits", "cam"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "cam": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    m = onnx.load(tmp)
    if not args.fp32:
        m = weights_to_fp16(m)
    onnx.checker.check_model(m)
    onnx.save(m, args.out)
    os.remove(tmp)
    print(f"✔ ONNX écrit : {args.out} ({os.path.getsize(args.out) / 1e6:.1f} Mo)")

    # 3) Vérifier ONNX Runtime vs PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    xs = torch.randn(3, 3, img_size, img_size)
    with torch.no_grad():
        tl, tc = wrapper(xs)
    ol, oc = sess.run(None, {"input": xs.numpy()})
    tp, op = torch.softmax(tl, 1).numpy(), torch.softmax(torch.from_numpy(ol), 1).numpy()
    print(f"  écart max probabilités : {np.abs(tp - op).max():.2e}")
    print(f"  écart max CAM (relatif) : {np.abs(tc.numpy() - oc).max() / (tc.abs().max().item() + 1e-9):.2e}")
    assert (tp.argmax(1) == op.argmax(1)).all()

    meta = {
        "arch": arch,
        "classes": classes,
        "input_size": img_size,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "resize": "bilinear (identique à albumentations/OpenCV INTER_LINEAR)",
    }
    meta_path = os.path.join(os.path.dirname(args.out), "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"✔ Métadonnées : {meta_path}")


if __name__ == "__main__":
    main()
