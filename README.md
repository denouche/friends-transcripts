# Friends transcripts

Ce projet rassemble des textes de la série Friends : les transcriptions du script et les transcriptions du doublage.

## Deux sources, deux textes différents

| Dossier | Contenu | Minuté | Correspond à ce qu'on entend en VF |
|---|---|---|---|
| [transcriptions/fr/](transcriptions/fr) | Le script US transcrit puis traduit en français par des fans, avec les indications de scène | Non | Non : c'est une traduction différente de celle du doublage |
| [dubs/fr/](dubs/fr) | Ce qui est réellement dit dans le doublage français, obtenu à partir de l'audio | Oui (`.srt`) | Oui |

Exemple, au début de S10E06 :

- **Transcription** : « Je suis tellement fatiguée de porter cette... énorme bague de fiançailles ! »
- **Doublage** : « Ah, si vous saviez ce que je suis crevée d'avoir apporté cet énorme bac de fiançailles ! »

Il n'existe pas de sous-titres officiels publics.

## Organisation du projet

- [transcriptions/fr/](transcriptions/fr) : une transcription par épisode au format Markdown, rangée par saison.
- [dubs/fr/](dubs/fr) : un fichier `.srt` par épisode (`s10e06.srt`), rangé par saison. Chaque réplique est préfixée par le personnage : `[Phoebe] Salut !`. Le fichier [episodes.json](dubs/fr/episodes.json) donne la saison, le numéro et le titre français de chaque épisode.
- [generated/](generated) : les versions construites automatiquement à partir des transcriptions, en Markdown et en Epub.
- [tools/](tools) : les outils de construction et de transcription.

## Comment les doublages sont obtenus

Les `.srt` de [dubs/fr/](dubs/fr) sont générés à partir de la piste audio française des épisodes, avec [tools/transcription/](tools/transcription) :

1. Transcription de la parole avec [WhisperX](https://github.com/m-bain/whisperX) (modèle Whisper `large-v3`).
2. Alignement mot à mot pour obtenir des timecodes précis.
3. Séparation des voix avec [pyannote](https://github.com/pyannote/pyannote-audio), puis identification de chaque personnage en comparant les voix avec de courts extraits de référence.

Le résultat est automatique : il reste des erreurs de transcription (mots mal compris) et d'attribution (mauvais personnage, ou `SPEAKER_XX` quand la voix n'a pas été reconnue). Les corrections à la main sont bienvenues.

## Contribuer

N'hésitez pas à faire une PR si vous repérez une erreur :

- dans les transcriptions : les fichiers à modifier sont dans [transcriptions/fr/](transcriptions/fr). Le dossier [generated/](generated) est reconstruit automatiquement une fois la PR mergée.
- dans les doublages : les fichiers à modifier sont dans [dubs/fr/](dubs/fr). Corriger un timecode, un texte ou un personnage directement dans le `.srt` suffit.

# Credits

Les transcriptions sont basées sur celles disponibles sur le site [http://www.fanfr.com](http://www.fanfr.com).
