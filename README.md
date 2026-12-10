# 🧠 Neuro-triage AI

**AI triage for brain MRI and head CT, inside Jira.** · **Triage IA des IRM cérébrales et scanners, directement dans Jira.**

[English](#english) · [Français](#français)

> ⚠️ Research and educational tool, **not a medical device**. Every suspicion must be confirmed by a radiologist.
> Outil de recherche et d'enseignement, **pas un dispositif médical**. Toute suspicion doit être confirmée par un radiologue.

| | |
|---|---|
| 🎬 Demo video / Vidéo de démo | https://youtu.be/OaR8Jy6aruk |
| 🏆 Devpost (Codegeist 2026) | https://devpost.com/software/neuro-triage-ai |
| 🌐 Web demo / Démo web | https://brain-tumor-app-dusky.vercel.app |

---

## English

### The problem
In a stroke, every minute counts. Yet brain scans often wait in a queue, all at the same priority, before anyone reads them.

### What it does
Neuro-triage AI is an **Atlassian Forge app for Jira and Jira Service Management**. A clinician attaches **one** brain MRI or head CT slice (PNG or JPEG) to a work item and clicks **Analyze with AI** in the *Neuro-triage* panel. The app:

1. **Detects the modality** (MRI or CT) with a first model.
2. **Reads the scan** with a specialized model:
   - **CT, stroke:** intracranial hemorrhage, ischemic stroke, or no visible lesion.
   - **MRI, tumors:** glioma, meningioma, pituitary tumor, or no tumor.
3. **Acts on the workflow:** raises the priority (*Highest* for suspected stroke, *High* for a suspected tumor or an uncertain result), adds a label (e.g. `ai-ischemic-stroke-suspected`) and posts an explained comment, so urgent cases rise to the top of the queue.

Each analysis covers **one image at a time**. The interface and comments are available in **English and French**.

### Safety rules
- A scan is called *normal* only above a **strict confidence threshold**; otherwise the app asks for a radiologist review.
- **Modality and colour checks** reject images that are not brain MRI/CT.
- A single 2D slice is analyzed; the app never replaces a clinical reading.

### Architecture (Forge app)
- **Forge UI Kit** `jira:issuePanel`: lists image attachments, starts the analysis, shows the result.
- **Forge resolvers + async events** (queue and consumer module, 300 s timeout): the analysis runs in the background, the UI never blocks.
- **Forge functions** (Node.js 24 runtime): server-side **ONNX Runtime (WebAssembly)** inference, same preprocessing as training.
- **Jira REST API** through Forge: reads attachments, posts the comment (ADF), adds the label, updates the priority, stores the result in an issue property.

### Models
| Task | Architecture | Input | Classes |
|---|---|---|---|
| Modality | CNN classifier | 224 px | MRI, CT (test accuracy 99.7 %) |
| Brain tumors (MRI) | EfficientNetV2-S | 384 px | Glioma, Meningioma, No tumor, Pituitary |
| Stroke (CT) | EfficientNetV2-S | 384 px | Hemorrhage, Ischemia, Normal |
| Lesion segmentation (MRI and CT) | Encoder-decoder, MobileNetV2 encoder | 256 px | lesion mask |

Models are trained in PyTorch, exported to **ONNX** (float16 weights) and run without a GPU.
Training data: public datasets, including Jun Cheng's *brain tumor dataset* (Figshare, CC BY 4.0) and the Turkish Ministry of Health TEKNOFEST 2021 stroke CT dataset.

### What is in this repository
```
brain-tumor-app/
├── public/          web prototype (static site, ONNX Runtime Web) and the ONNX models
│   ├── model/       *.onnx + *_meta.json (classes, input size, thresholds)
│   └── protocols/   clinical guidance texts (stroke, tumor)
├── training/        train.py, model_def.py, export_onnx.py (PyTorch → ONNX)
├── streamlit-hf/    alternative Streamlit version (Hugging Face Spaces)
└── vercel.json      static deployment of public/
```

### Try it
- **In Jira:** install the app with the installation link given to the judges on Devpost, open a work item, attach a brain MRI or head CT slice, open the *Neuro-triage* panel and click **Analyze with AI**. The first run downloads the models (up to one minute); later runs take about 10 seconds.
- **In the browser:** open the [web demo](https://brain-tumor-app-dusky.vercel.app) and drop one image. Images never leave your computer.
- **Locally:** `cd brain-tumor-app/public && python -m http.server 8000`, then open http://localhost:8000.

### Retrain
```bash
pip install albumentations onnx onnxruntime onnxscript
python brain-tumor-app/training/train.py --data /path/to/dataset --epochs 30
python brain-tumor-app/training/export_onnx.py --ckpt runs/best.pth --out brain-tumor-app/public/model/brain_tumor.onnx
```

---

## Français

### Le problème
Lors d'un AVC, chaque minute compte. Pourtant, les images cérébrales attendent souvent dans une file, toutes à la même priorité, avant d'être lues.

### Ce que fait l'application
Neuro-triage AI est une **application Atlassian Forge pour Jira et Jira Service Management**. Un soignant joint **une** coupe d'IRM cérébrale ou de scanner (PNG ou JPEG) à un ticket, puis clique sur **Analyze with AI** dans le panneau *Neuro-triage*. L'application :

1. **Reconnaît la modalité** (IRM ou scanner) grâce à un premier modèle.
2. **Lit l'image** avec un modèle spécialisé :
   - **Scanner, AVC :** hémorragie intracrânienne, AVC ischémique ou pas de lésion visible.
   - **IRM, tumeurs :** gliome, méningiome, tumeur hypophysaire ou absence de tumeur.
3. **Agit sur le flux de travail :** relève la priorité (*Highest* en cas d'AVC suspecté, *High* en cas de tumeur suspectée ou de résultat incertain), ajoute un label (par exemple `ia-avc-ischemique-suspect`) et publie un commentaire explicatif. Les cas urgents remontent en tête de file.

Chaque analyse porte sur **une seule image**. L'interface et les commentaires existent en **français et en anglais**.

### Règles de sécurité
- Une image n'est déclarée *normale* qu'au-dessus d'un **seuil de confiance strict** ; sinon, l'application demande une relecture par un radiologue.
- Des **contrôles de modalité et de couleur** écartent les images qui ne sont pas des IRM ou scanners cérébraux.
- Une seule coupe 2D est analysée ; l'application ne remplace jamais une lecture clinique.

### Architecture (application Forge)
- **Forge UI Kit** `jira:issuePanel` : liste les images jointes, lance l'analyse, affiche le résultat.
- **Resolvers Forge + événements asynchrones** (file et module consumer, délai de 300 s) : l'analyse tourne en arrière-plan, l'interface ne se bloque jamais.
- **Fonctions Forge** (Node.js 24) : inférence **ONNX Runtime (WebAssembly)** côté serveur, avec le même prétraitement qu'à l'entraînement.
- **API REST Jira** via Forge : lecture des pièces jointes, commentaire (ADF), label, priorité, résultat enregistré dans une propriété du ticket.

### Modèles
| Tâche | Architecture | Entrée | Classes |
|---|---|---|---|
| Modalité | classifieur CNN | 224 px | IRM, scanner (précision en test 99,7 %) |
| Tumeurs cérébrales (IRM) | EfficientNetV2-S | 384 px | Gliome, méningiome, absence de tumeur, hypophyse |
| AVC (scanner) | EfficientNetV2-S | 384 px | Hémorragie, ischémie, normal |
| Segmentation des lésions (IRM et scanner) | Encodeur-décodeur, encodeur MobileNetV2 | 256 px | masque de lésion |

Les modèles sont entraînés avec PyTorch, exportés en **ONNX** (poids float16) et tournent sans GPU.
Données : jeux publics, dont le *brain tumor dataset* de Jun Cheng (Figshare, CC BY 4.0) et le jeu de scanners AVC TEKNOFEST 2021 du ministère turc de la Santé.

### Contenu du dépôt
Voir l'arborescence dans la partie anglaise : `public/` (prototype web et modèles ONNX), `training/` (entraînement et export), `streamlit-hf/` (version Streamlit), `vercel.json` (déploiement). Notes techniques détaillées en français : [`brain-tumor-app/README.md`](brain-tumor-app/README.md).

### Essayer
- **Dans Jira :** installez l'application avec le lien d'installation fourni au jury sur Devpost, ouvrez un ticket, joignez une coupe d'IRM ou de scanner, ouvrez le panneau *Neuro-triage* et cliquez sur **Analyze with AI**. La première analyse télécharge les modèles (jusqu'à une minute) ; les suivantes prennent environ 10 secondes.
- **Dans le navigateur :** ouvrez la [démo web](https://brain-tumor-app-dusky.vercel.app) et déposez une image. Les images ne quittent jamais votre ordinateur.
- **En local :** `cd brain-tumor-app/public && python -m http.server 8000`, puis ouvrez http://localhost:8000.

---

Developed by / Développé par **Georges MENYE BIBI** — Codegeist 2026, *Apps for Specialized Industries*.
