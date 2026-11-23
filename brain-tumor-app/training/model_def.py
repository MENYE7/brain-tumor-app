"""Définition commune du modèle (entraînement, export ONNX, app Streamlit).

Structure : backbone convolutionnel -> moyenne spatiale -> tête MLP
    Dropout -> Linear(C, 128) -> ReLU -> Dropout -> Linear(128, n_classes)

Cette structure permet de calculer un Grad-CAM *exact* sans rétropropagation
(utile dans le navigateur, où ONNX Runtime Web ne calcule pas de gradients).
"""
import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_ARCHS = ("resnet50", "efficientnet_v2_s")


def make_head(in_features: int, n_classes: int, p: float = 0.2) -> nn.Sequential:
    return nn.Sequential(
        nn.Dropout(p=p),
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Dropout(p=p),
        nn.Linear(128, n_classes),
    )


def build_model(arch: str = "resnet50", n_classes: int = 4, pretrained: bool = False) -> nn.Module:
    """Construit le réseau complet. Les clés du state_dict de 'resnet50'
    sont identiques à celles du modèle d'origine (brain_tumor_model.pth)."""
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = make_head(m.fc.in_features, n_classes)
    elif arch == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = make_head(m.classifier[1].in_features, n_classes, p=0.3)
    else:
        raise ValueError(f"Architecture non supportée : {arch}. Choix : {SUPPORTED_ARCHS}")
    return m


def split_model(model: nn.Module, arch: str):
    """Renvoie (extracteur_de_caractéristiques, tête MLP)."""
    if arch == "resnet50":
        feats = nn.Sequential(*list(model.children())[:-2])  # jusqu'à layer4
        return feats, model.fc
    if arch == "efficientnet_v2_s":
        return model.features, model.classifier
    raise ValueError(arch)


class ModelWithCAM(nn.Module):
    """Sorties : logits [B, K] et cartes Grad-CAM [B, K, h, w] (une par classe).

    Grad-CAM : alpha_k^c = moyenne spatiale de d(logit_c)/dA_k.
    Avec moyenne -> Linear -> ReLU -> Linear, ce gradient est identique en tout
    point : alpha^c = (W2[c] * 1[h>0]) @ W1 / (h*w). On l'obtient donc
    analytiquement, ce qui donne exactement le Grad-CAM de l'autograd.
    """

    def __init__(self, model: nn.Module, arch: str):
        super().__init__()
        self.features, head = split_model(model, arch)
        self.fc1, self.fc2 = head[1], head[4]

    def forward(self, x):
        a = self.features(x)                      # [B, C, h, w]
        pooled = a.mean(dim=(2, 3))               # [B, C]
        hid = self.fc1(pooled)                    # [B, 128]
        mask = (hid > 0).to(a.dtype)              # dérivée de ReLU
        logits = self.fc2(torch.relu(hid))        # [B, K]
        # alpha[b, k, c] = sum_j W2[k, j] * mask[b, j] * W1[j, c]
        alpha = torch.einsum("kj,bj,jc->bkc", self.fc2.weight, mask, self.fc1.weight)
        alpha = alpha / (a.shape[2] * a.shape[3])
        cam = torch.relu(torch.einsum("bkc,bchw->bkhw", alpha, a))
        return logits, cam


def load_checkpoint(path: str, device: str = "cpu"):
    """Accepte l'ancien format (state_dict brut ResNet-50) et le nouveau
    format dict {arch, classes, img_size, state_dict} produit par train.py."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        arch = ckpt.get("arch", "resnet50")
        classes = ckpt.get("classes")
        img_size = ckpt.get("img_size", 224)
        sd = ckpt["state_dict"]
    else:
        arch, classes, img_size, sd = "resnet50", None, 224, ckpt
    head_key = "fc.4.weight" if arch == "resnet50" else "classifier.4.weight"
    n_classes = sd[head_key].shape[0]
    model = build_model(arch, n_classes)
    model.load_state_dict(sd)
    model.eval()
    return model, arch, classes, img_size
