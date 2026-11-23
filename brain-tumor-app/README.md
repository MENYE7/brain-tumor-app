# 🧠 IA Neurologie — Classification des tumeurs cérébrales sur IRM

Outil pédagogique qui classe une IRM cérébrale en **gliome, méningiome, tumeur hypophysaire
ou absence de tumeur**. Il affiche aussi une **carte d'attention Grad-CAM** qui montre les zones
ayant guidé le modèle.

> ⚠️ Projet de recherche et d'enseignement. Ce n'est pas un dispositif médical.

---

## Pourquoi ça ne marchait pas sur Vercel

| Problème | Explication |
|---|---|
| **Streamlit** | Streamlit est un serveur permanent avec une connexion WebSocket ouverte en continu. Vercel exécute des *fonctions* courtes (ASGI/WSGI : FastAPI, Flask…) ; Streamlit n'est pas compatible. |
| **Dockerfile** | Vercel ignore les Dockerfile : il n'exécute pas de conteneurs. |
| **PyTorch** | `torch` + `torchvision` pèsent largement plus que la limite d'une fonction Python Vercel (500 Mo décompressés). Sans index CPU, pip installe en plus la version CUDA (plusieurs Go). |
| **vercel.json** | `"src": "/"` avec `@vercel/python` ne désigne aucun fichier Python valide, et `app.py` n'expose pas d'objet `app` ASGI/WSGI. |
| Dockerfile (bonus) | `libaio1` n'existe plus sous ce nom dans les Debian récentes, et Python 3.9 n'est plus maintenu. |

## La solution : le modèle tourne dans le navigateur

Le modèle a été converti en **ONNX** et s'exécute avec **ONNX Runtime Web** directement sur l'appareil
de l'utilisateur. Le site devient purement statique, ce qui est le cas idéal pour Vercel :

- **Aucun serveur, aucune limite de taille de fonction, gratuit** sur le plan Hobby.
- **Confidentialité** : les IRM ne quittent jamais l'ordinateur du patient ou du médecin.
  C'est un vrai argument pour des données de santé.
- **Résultats identiques** au modèle PyTorch d'origine : écart de probabilité < 0,2 % (vérifié).
- Poids stockés en float16 : 47,5 Mo au lieu de 95 Mo, calculs en float32.

### Déployer sur Vercel

**Option A — GitHub (recommandé)**
1. Poussez ce dossier sur un dépôt GitHub (le `.pth` est exclu par `.gitignore`, ce n'est pas un problème).
2. Sur vercel.com : *Add New → Project* → importez le dépôt.
3. Framework Preset : **Other**. Ne changez rien d'autre : `vercel.json` indique de servir `public/`.
4. *Deploy*.

**Option B — en ligne de commande**
```bash
npm i -g vercel
vercel        # aperçu
vercel --prod # production
```

**Tester en local**
```bash
cd public && python -m http.server 8000   # puis ouvrir http://localhost:8000
```

---

## ⚠️ À vérifier absolument : l'ordre des classes

Le modèle sort 4 nombres. L'application d'origine les nommait dans cet ordre :
`Glioma, Meningioma, Pituitary, No Tumor`.

**Mais** si le modèle a été entraîné avec `torchvision.datasets.ImageFolder` sur le jeu Kaggle,
l'ordre réel est alphabétique selon les noms de dossiers : `glioma, meningioma, notumor, pituitary`.
Dans ce cas, **« Pituitary » et « No Tumor » sont inversés** dans l'affichage.

Test rapide : analysez quelques images que vous savez « sans tumeur ». Si l'application répond
« Tumeur hypophysaire », corrigez l'ordre dans `public/model/meta.json` :
```json
"classes": ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
```
Aucune autre modification n'est nécessaire. Le nouveau script d'entraînement enregistre l'ordre
dans le checkpoint, donc ce problème disparaît après un ré-entraînement.

---

## Améliorer le modèle

Le modèle actuel (ResNet-50) est correct, mais sa qualité dépend avant tout de **l'entraînement**.
`training/train.py` applique les bonnes pratiques actuelles :

- **Déduplication** : le jeu Kaggle « Brain Tumor MRI » contient des doublons, y compris entre
  `Training` et `Testing`. Cela gonfle artificiellement les scores publiés (souvent 99 %+).
- **EfficientNetV2-S** pré-entraîné ImageNet en 384×384 par défaut (`--arch resnet50` reste possible).
- AdamW, warmup + cosinus, label smoothing, précision mixte, rééquilibrage des classes,
  augmentations adaptées à l'IRM, arrêt anticipé sur le F1 macro.
- **Rapport clinique** : sensibilité et spécificité par classe, matrice de confusion, TTA.

Dans Google Colab (GPU) :
```bash
pip install albumentations onnx onnxruntime onnxscript
python training/train.py --data /content/brain-tumor-mri --epochs 30
python training/export_onnx.py --ckpt runs/best.pth --out public/model/brain_tumor.onnx
```
Puis redéployez : le site utilise automatiquement le nouveau modèle et ses classes.

### Soyons honnêtes sur l'état de l'art
Sur ce type de jeu (coupes 2D d'une seule source), tous les bons réseaux modernes atteignent des
scores très élevés. Le facteur limitant n'est pas l'architecture mais **les données**. Pour se
rapprocher d'un usage clinique, il faudrait :
- des IRM 3D multi-séquences (T1, T1c, T2, FLAIR) au format DICOM/NIfTI, par exemple BraTS ;
- une validation externe sur des images d'autres hôpitaux et d'autres machines ;
- de la segmentation (nnU-Net, référence actuelle), pas seulement de la classification ;
- un cadre réglementaire (marquage CE / FDA) avant tout usage sur patient.

---

## Structure

```
brain-tumor-app/
├── public/                  ← le site déployé sur Vercel
│   ├── index.html · app.js · core.js · style.css
│   └── model/brain_tumor.onnx · meta.json
├── vercel.json · .vercelignore · .gitignore
├── training/                ← entraînement + export (Colab)
│   ├── model_def.py · train.py · export_onnx.py
├── streamlit-hf/            ← alternative Streamlit (Hugging Face Spaces, Render, Cloud Run)
│   ├── app.py · Dockerfile · requirements.txt · README.md · model_def.py
└── model/                   ← placez-y brain_tumor_model.pth (non inclus, vous l'avez déjà)
```

**Garder Streamlit ?** Le dossier `streamlit-hf/` est prêt pour **Hugging Face Spaces**
(gratuit, 16 Go de RAM) : voir son README. Le Dockerfile corrigé fonctionne aussi sur Render,
Railway ou Google Cloud Run.

Développé par Georges MENYE BIBI.
