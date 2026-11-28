# Transcription du doublage

`transcribe.py` transcrit la piste audio française d'épisodes vidéo et produit, pour chacun, un `.srt` (une réplique par entrée, préfixée par le personnage) et un `.txt` (répliques regroupées par prise de parole).

## Prérequis

- Python 3.11
- Un GPU NVIDIA est recommandé : le script est réglé pour tenir dans 4 Go de VRAM. Sans GPU, il tourne sur CPU, beaucoup plus lentement.
- Un token Hugging Face (`HF_TOKEN`), avec les conditions d'utilisation acceptées pour les modèles `pyannote/speaker-diarization-3.1` et `pyannote/wespeaker-voxceleb-resnet34-LM`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Avec un GPU, les bibliothèques CUDA installées par pip doivent être visibles :

```bash
export LD_LIBRARY_PATH=$(python3 -c 'import os, glob; print(":".join(glob.glob(os.path.abspath(".venv/lib/python*/site-packages/nvidia/*/lib"))))'):$LD_LIBRARY_PATH
```

## Extraits de voix de référence

Pour reconnaître les personnages, le script compare chaque réplique avec de courts extraits audio (au moins 1 s, idéalement plusieurs secondes d'une seule voix). Ils ne sont pas fournis dans ce repo, car ce sont des extraits de la série.

Nommage : `<Personnage>_<n>.wav` dans un même dossier (`Joey_1.wav`, `Joey_2.wav`…), ou un sous-dossier par personnage.

Pour extraire un passage de la piste française :

```bash
ffmpeg -ss 00:07:24.000 -to 00:07:47.000 -i ./Friends.S10E04.mkv -map 0:a:m:language:fre -ac 1 -ar 16000 Joey_1.wav
```

## Utilisation

```bash
export HF_TOKEN=...
python transcribe.py ./episodes/ --voices ./voices --output ./output/
```

- `input_path` : un fichier vidéo ou un dossier (parcouru récursivement).
- `--voices` : le dossier des extraits de référence. Sans lui, les répliques sont attribuées à `SPEAKER_XX`.
- `--threshold` : seuil de similarité pour attribuer un personnage (0,48 par défaut).
- `--force` : réécrit les fichiers déjà produits.

Les fichiers de sortie gardent le nom de la vidéo. Pour les ajouter à [dubs/fr/](../../dubs/fr), renomme-les selon le slug de l'épisode (`Friends.S10E06....srt` → `Saison_10/s10e06.srt`).

Les réglages (modèle, seuils de détection de la parole, de séparation des voix et d'identification) sont en tête de `transcribe.py`.
