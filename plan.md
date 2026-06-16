# Witch Hat Atelier - Roadmap Reconnaissance de Sigils et Sorts

## Vision

Construire un système capable de :

1. Reconnaître des sigils dessinés à la main.
2. Identifier des signes et composants magiques.
3. Reconstruire la structure d'un cercle magique complet.
4. Reconnaître ou inférer le sort représenté.
5. Fournir une base de recherche et d'exploration pour la communauté.

---

## État d'implémentation (2026-06)

| Jalon | Statut |
|-------|--------|
| 1–5 | Implémenté |
| 6 | Partiel (triplet + contrastive optionnel + nearest/classify JSON+SVG ; pas de recherche full-text) |
| 6.5 | Implémenté (seuil de similarité, `NO_MATCH`, `--allow-reject`) |
| 7 | Partiel (génération synthétique + revue humaine CLI) |
| 8–10 | Non commencé |
| 11 | Partiel (`recognize`, `nearest`, `classify` ; pas `search` ni viz) |

**CLI actuelle :** `prepare`, `train`, `evaluate`, `compare`, `recognize`, `classify`, `nearest`, `synthetic generate`, `synthetic review`

**Modèles :** `rf`, `xgb`, `lstm`, `transformer`, `embedding`

**Entrées inférence :** JSON et SVG

**Prochaine priorité :** segmentation (jalon 8), puis graphes spatiaux (jalon 9)

---

# Jalon 1 — Préparation du dataset

## Objectif

Obtenir un dataset propre, versionné et exploitable par tous les modèles.

## Actions

### Structurer le format

Créer un format unique :

```json
{
  "id": "...",
  "sign": "water",
  "data": [
    [
      {"x":0.1,"y":0.2,"t":0}
    ]
  ],
  "pose": {}
}
```

### Créer les splits

* Train
* Validation
* Test

Objectif :

```text
70% Train
15% Validation
15% Test
```

### Vérifier la qualité

* Détection des doublons
* Détection des erreurs de labels
* Vérification de l'équilibre des classes

### Générer des statistiques

* Nombre de dessins par classe
* Nombre moyen de strokes
* Nombre moyen de points
* Répartition des rotations

---

# Jalon 2 — Framework d'expérimentation

## Objectif

Pouvoir lancer et comparer facilement plusieurs modèles.

## Actions

Créer une CLI :

```bash
wha train
wha evaluate
wha compare
```

### Structure projet

```text
project/
├── datasets/
├── configs/
├── models/
├── runs/
├── reports/
└── cli/
```

### Gestion des runs

Chaque entraînement génère :

```text
runs/
└── run_xxx/
    ├── config.yaml
    ├── metrics.json
    ├── weights.pt
    └── report.md
```

### Comparaison automatique

Commande :

```bash
wha compare
```

Sortie :

```text
Model         Accuracy     F1
--------------------------------
RandomForest  88.0%
XGBoost       88.1%
LSTM          89.3%
Transformer   92.1%
```

---

# Jalon 3 — Pipeline de normalisation

## Objectif

Réduire la variabilité inutile.

## Actions

### Normaliser

* Translation
* Rotation
* Échelle

### Calculer des features

Pour chaque point :

```text
x
y
dx
dy
dt
pen_up
```

### Uniformiser les séquences

* Rééchantillonnage
* Nombre de points constant

---

# Jalon 4 — Modèles baseline

## Objectif

Établir une référence simple.

## Actions

### Modèle 1

Random Forest

### Modèle 2

XGBoost

### Modèle 3

LSTM

Comparer :

* Accuracy
* F1
* Temps d'inférence

---

# Jalon 5 — Encodeur Transformer

## Objectif

Construire le premier modèle de production.

## Actions

### Entrée

```text
[x, y, dx, dy, dt, pen_up]
```

### Sortie

Classe du sigil :

```text
water
fire
air
earth
...
```

### Évaluation

Mesurer :

* Accuracy
* F1
* Confusion Matrix

### Livrable

Premier modèle robuste de reconnaissance.

---

# Jalon 6 — Embeddings et recherche de similarité

## Objectif

Créer une représentation vectorielle des sigils.

## Actions

### Remplacer la classification pure

Produire :

```text
Drawing
    ↓
Embedding 256D
```

### Entraîner

* Contrastive Learning
* Triplet Loss

### Développer

Commande :

```bash
wha nearest runs/<run_embedding> sample.json
# Entrées acceptées : JSON ou SVG. Scores affichés en %.
```

Résultat :

```text
water 98%
water 96%
water 95%
```

---
Jalon 6.5 — Détection de non-correspondance (rejet / faux positifs)
Objectif
Permettre au système de dire :
“ce dessin ne correspond à aucun sigil connu”
Problème résolu
Éviter la classification forcée des embeddings quand le signal est absent (out-of-distribution / faux positifs).
---
Actions
1. Seuil de similarité
Après recherche des voisins :
```
Drawing
   ↓
Embedding
   ↓
Nearest neighbor
   ↓
si score < threshold → NO_MATCH
```
Exemple :
```bash
wha nearest runs/<run> sample.json --allow-reject
# ou : wha classify sample.json --allow-reject
```
Résultat :
```
NO_MATCH
```
---
2. Définition d’un seuil
Distance max acceptable
ou percentile (ex : 95e percentile des distances connues)
ou margin learning
---
3. Classe explicite optionnelle
Alternative :
ajouter une classe UNKNOWN
ou ne pas forcer softmax (embedding-only + seuil)
---
4. Intégration pipeline
```
Drawing
   ↓
Embedding
   ↓
Nearest neighbors
   ↓
si distance > seuil → "cela ne ressemble à rien"
sinon → label sigil
```
---
Impact
Indispensable pour :
éviter faux positifs
stabiliser les données synthétiques (Jalon 7)
améliorer l’UX (validation humaine fiable)
---
Option CLI
```bash
wha classify sample.json --allow-reject
# ou : wha recognize sample.json --allow-reject  (classifieurs softmax)
```
output:
NO_MATCH

---

# Jalon 7 — Génération de données synthétiques

## Objectif

Augmenter le dataset. Faire un outil qui permet de présenter à l'utilisateur un sigil et de demander s'il ressemble a un sigil en particulier, puis permettre d'accepter et refuser la proposition

## Actions

### À partir des SVG canoniques

Générer :

* Rotation
* Étirement
* Déformation locale
* Bruit contrôlé

### Simulateur de dessin humain

Introduire :

* Tremblements
* Variations d'angles
* Variations de vitesse
* Acceptation

### Validation

Comparer les distributions :

* Réel
* Synthétique

---

# Jalon 8 — Extraction de composants

## Objectif

Découvrir automatiquement les sous-structures.

## Actions

### Segmentation

Identifier :

* Lignes
* Cercles
* Arcs
* Signes

### Clustering

Regrouper :

* Formes similaires
* Variantes d'un même sigil

### Construction d'une bibliothèque

Créer :

```text
Primitive Library
```

réutilisable pour les étapes suivantes.

---

# Jalon 9 — Analyse des cercles magiques complets

## Objectif

Passer du sigil au sort.

## Actions

### Détection

Identifier :

* Cercles
* Sigils
* Signs

### Positionnement

Mesurer :

* Distance
* Angle
* Orientation

### Création du graphe

Noeuds :

```text
Circle
Sigil
Sign
```

Arêtes :

```text
contains
intersects
distance
angle
```

---

# Jalon 10 — Graph Neural Network

## Objectif

Comprendre la grammaire des sorts.

## Actions

### Entrée

Graphe spatial du cercle magique.

### Sortie

Classification :

```text
Ice Spear
Water Shield
Dispersion Field
...
```

ou

```text
Unknown Spell
```

pour les nouvelles découvertes.

---

# Jalon 11 — Outils communautaires

## Objectif

Mettre les résultats à disposition.

## Actions

### Recherche

```bash
wha search
```

### Reconnaissance

```bash
wha recognize
```

### Similarité

```bash
wha nearest
```

### Exploration

Visualisation :

* Embeddings
* Clusters
* Familles de sigils

---

# Ordre de priorité recommandé

1. Dataset propre
2. CLI d'expérimentation
3. Baselines
4. Transformer
5. Embeddings
6. Génération synthétique
7. Segmentation
8. Graphes spatiaux
9. GNN
10. Outils communautaires

Le succès du projet dépend principalement des jalons 1 à 6. Les jalons 7 à 12 constituent les évolutions avancées permettant d'atteindre une compréhension complète de la structure magique de Witch Hat Atelier.
