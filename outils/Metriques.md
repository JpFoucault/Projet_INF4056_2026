# Comprendre les scores

L’évaluateur du train et le correcteur utilisent les mêmes fonctions de mesure. Chaque score normalisé varie de 0 à 1 (1 est le meilleur résultat).

- **Restauration** : gain de PSNR par rapport à la vidéo d’entrée, calculé à partir des erreurs quadratiques agrégées sur toute la vidéo ; un gain négatif vaut 0, un gain d’au moins 6 dB vaut 1. Les vidéos sont comparées après décodage. La référence est la vidéo propre, en couleur.
- **Segmentation** : moyenne de l’IoU binaire (premier plan contre fond) et de l’IoU moyen des instances, agrégées sur toute la vidéo. Les pixels à segmenter sont les pixels visibles.
- **Localisation** : pour chaque objet suffisamment visible (au moins 25 % de sa surface), une position correcte obtient un score de 1, décroissant linéairement jusqu’à 0 à la distance seuil `max(8, 0.08 * diagonale_image)` en pixels. Une position manquante vaut 0. Le score est la moyenne de ces valeurs.
- **Suivi** : parmi les positions de référence suffisamment visibles, proportion pour laquelle l’identifiant prédit le plus proche (à distance strictement inférieure au seuil précédent) correspond à l’identité attendue. Le nombre de changements d’identifiant est aussi affiché à titre de diagnostic.

Une correspondance globale unique entre les identifiants prédits et les identifiants de référence est calculée sur l’ensemble de la vidéo, à partir des masques et positions disponibles. Cela permet de choisir librement les numéros d’identifiants, mais ne permet pas de changer d’identité en cours de vidéo.

Le score global d’une vidéo est :

`0.10 * restauration + 0.30 * segmentation + 0.40 * localisation + 0.20 * suivi`

Le score moyen d’un jeu est la moyenne des scores de ses trois vidéos, de niveaux easy, medium et hard. Il n’est pas directement une note sur 20. Le barème figure dans le sujet. Les points de classement compétitif ne peuvent être déterminés qu’après réception de tous les projets.
