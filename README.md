# TP3 — Modèles de recherche d'information et mesures de similarité

Ce dépôt contient l'implémentation complète (*from scratch*), les tests unitaires, le notebook d'expérimentation, les résultats exportés et le rapport de la **Séance de travaux pratiques 3 : *Information Retrieval Models and Similarity*** (**Master 2 — Informatique**).

---

## Prérequis et installation

* **Version de Python :** Python 3.10 ou supérieur (testé avec Python 3.13)
* **Dépendances :** `scikit-learn`, `pandas`, `pytest`, `rank-bm25`, `matplotlib`

Pour installer les dépendances dans un environnement propre :

```bash
pip install -r requirements.txt
```

---

## Exécution du projet

### 1. Lancer les tests unitaires

Depuis la racine du dépôt :

```bash
PYTHONPATH=. pytest -v
```

### 2. Exécuter les expérimentations

Ouvrir et exécuter le notebook `notebooks/TP3_experiments.ipynb` (sous Google Colab, Jupyter Notebook ou VS Code) :

```bash
PYTHONPATH=. jupyter nbconvert --to notebook --execute notebooks/TP3_experiments.ipynb --inplace
```

---

## Choix d'implémentation et conventions

* **Prétraitement unique (`src/preprocessing.py`) :** conversion en minuscules et tokenisation par expression régulière alphanumérique (`[a-z0-9]+`) appliquées à l'identique sur les documents et les requêtes, sans *stemming*, lemmatisation ni suppression de mots vides. Les chaînes vides retournent `[]`.
* **Modèle booléen (`src/boolean_model.py`) :** construction d'un index inversé (`terme -> ensemble de doc_id`), opérateurs `AND` (intersection), `OR` (union) et `NOT` évalué par rapport à l'univers complet des documents du corpus (`univers - ensemble`), avec support des parenthèses et priorité des opérateurs (`NOT` > `AND` > `OR`). Les termes absents du corpus renvoient un ensemble vide.
* **Mesures de similarité (`src/similarity.py`) :** implémentation *from scratch* des similarités de Jaccard et de Dice sur ensembles de termes uniques, ainsi que du produit scalaire, de la norme $L_2$ et de la similarité cosinus sur vecteurs numériques.
  * *Convention ensembles vides (Jaccard et Dice) :* retourne `1.0` lorsque les deux ensembles comparés sont vides.
  * *Convention vecteurs nuls (Cosinus) :* retourne `0.0` lorsqu'au moins un des deux vecteurs a une norme nulle.
* **Modèle vectoriel TF-IDF (`src/vector_space_model.py`) :** fréquence brute $\text{TF}(t, d)$, fréquence inverse de document $\text{IDF}(t) = \log(N / \text{df}(t))$ (logarithme naturel), poids $\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$ et classement par similarité cosinus. Validation comparative réalisée avec `TfidfVectorizer` de `scikit-learn`.
* **Modèle probabiliste BM25 (`src/bm25.py`) :** implémentation *from scratch* utilisant la formule $\text{IDF}(t) = \log\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$, analyse de sensibilité des hyperparamètres $k_1$ (saturation de la fréquence de terme) et $b$ (normalisation par longueur de document relative à `avgdl`), et sommation des contributions en cas de termes répétés dans la requête.
* **Tri déterministe (`src/ranking.py`) :** classement par score décroissant puis par identifiant de document croissant (`doc_id`) en cas d'égalité.

---

## Architecture du dépôt

```text
TP3_Information_Retrieval_Models_Similarity/
├── README.md
├── requirements.txt
├── data/
│   └── corpus.csv
├── src/
│   ├── preprocessing.py
│   ├── boolean_model.py
│   ├── similarity.py
│   ├── vector_space_model.py
│   ├── bm25.py
│   └── ranking.py
├── tests/
│   ├── test_boolean_model.py
│   ├── test_similarity.py
│   ├── test_vector_space_model.py
│   └── test_bm25.py
├── notebooks/
│   └── TP3_experiments.ipynb
└── report/
    ├── TP3_report.pdf
    └── results/
        ├── similarity_results.csv
        ├── tfidf_results.csv
        └── bm25_parameter_comparison.csv
```
