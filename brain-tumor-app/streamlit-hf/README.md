---
title: IA Neurologie - Tumeurs cérébrales
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
short_description: Classification d'IRM cérébrales avec Grad-CAM (pédagogique)
---

# IA Neurologie — version Streamlit

Ce dossier est un Space Hugging Face prêt à l'emploi (l'en-tête ci-dessus est lu par Hugging Face).

1. Créez un Space sur https://huggingface.co/new-space avec **SDK : Docker**.
2. Envoyez le contenu de ce dossier, avec `brain_tumor_model.pth` dans `model/`
   (fichier > 10 Mo : `git lfs install && git lfs track "*.pth"` avant le commit,
   ou glissez-le dans l'onglet « Files » du Space).
3. Le Space se construit seul et l'application s'ouvre sur l'URL du Space.

Test en local :

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run app.py
```
