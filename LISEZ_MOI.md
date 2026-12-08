# Projet INF4056 — Analyse d’images

## 1. Avant de commencer

Décompressez l’archive et ouvrez le dossier dans VS Code. Lisez `Sujet.pdf`.

Installez Python 3.12 si nécessaire. Dans le terminal PowerShell de VS Code, à la racine du dossier (là où se trouve `tester.py`) :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-2026.txt
```

Sous Linux ou macOS, utilisez `python3.12 -m venv .venv`, puis `.venv/bin/python -m pip install -r requirements-2026.txt`. Dans les commandes ci-dessous, remplacez alors `.\.venv\Scripts\python.exe` par `.venv/bin/python`.

## 2. Développer et tester

Complétez `rendu/pipeline.py`. Il lit et écrit déjà les fichiers attendus, mais ne détecte aucun objet et n’améliore pas les images. Vous pouvez ajouter vos propres modules Python dans `rendu/`.

**Premier essai :**

```powershell
.\.venv\Scripts\python.exe tester.py train easy
```

Le squelette doit produire les trois fichiers dans `resultats/train/easy/`. Un faible score est normal avant de compléter le code.

**Évaluer votre solution sur les trois vidéos du train :**

```powershell
.\.venv\Scripts\python.exe tester.py
```

Le script exécute le pipeline, vérifie les formats et affiche les scores. Le tableau récapitulatif se trouve dans `resultats/train/scores.csv`.

**Essayer sur les trois vidéos de test :**

```powershell
.\.venv\Scripts\python.exe tester.py test
```

Vous obtenez les résultats et un contrôle des formats, mais aucun score : les références test ne sont pas fournies. Pour ne traiter qu’une vidéo, ajoutez `easy`, `medium` ou `hard` à la commande. Chaque test remplace les anciennes sorties de la vidéo concernée. Vous pouvez ouvrir `restored.mp4` avec votre lecteur vidéo habituel.

Si l’environnement virtuel est activé, `python tester.py` suffit.

## 3. Remettre le projet

Dans `rendu/`, complétez `groupe.json` (noms et prénoms réels de tous les membres, en adaptant le nombre d’entrées) et `analyse.md`. Conservez le code et uniquement les ressources nécessaires à son exécution. N’y copiez ni vidéos ni fichiers de résultats.

```powershell
.\.venv\Scripts\python.exe remettre.py
```

Le programme crée le ZIP au bon nom (par exemple `DUPONT_LEGALL_MARTIN.zip`) et vérifie sa conformité. Déposez **uniquement ce ZIP** sur Moodle. Ne déposez pas le dossier du projet entier. Si vous corrigez votre code après avoir créé le ZIP, relancez la commande.

Vous pouvez également vérifier une archive déjà créée avec `remettre.py NOM_DU_GROUPE.zip`. Le contrôle du ZIP est statique : il ne garantit pas les performances du programme. Testez toujours votre pipeline avant de remettre le projet.

## Repères utiles

- Les vidéos se trouvent dans `donnees/train/` et `donnees/test/`.
- Le train comprend `noisy.mp4`, `clean.mp4`, les centres et les masques de référence. Dans `gt_instances.npz`, `instances_visible` contient les étiquettes visibles à prédire. `instances_clean` décrit les objets visibles avant les dégradations extérieures ; `occluders` indique les occultants externes. Les fractions de visibilité de `gt_details.csv` servent à l’évaluation.
- Pour les sorties, la clé du NPZ doit être `instances` (et non `instances_visible`). Utilisez de préférence les identifiants 1 à 4 ; le correcteur accepte des identifiants entiers de 1 à 65535. Les identifiants doivent rester cohérents entre le CSV et les masques.
- Le dossier `outils/` contient les fonctions d’évaluation et de validation ; il n’est pas à modifier ni à remettre. Le fichier `outils/Metriques.md` décrit les scores.
- Le ZIP est limité à 30 Mio, 100 entrées et 40 Mio décompressés (12 Mio maximum par fichier). Les ressources fixes peuvent être placées dans `rendu/ressources/` au format JSON, TXT, NPY, NPZ, PNG ou JPEG.
