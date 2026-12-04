# TP3_Information_Retrieval_Models_Similarity-
Ce dépôt contient l'implémentation, les tests unitaires, le notebook d'expérimentation, les tableaux de résultats et le rapport de la séance de travaux pratiques 3 : *Information Retrieval Models and Similarity*
# Choix d'implémentation et conventions :
Prétraitement unique et partagé (src/preprocessing.py) : conversion en minuscules et tokenisation alphanumérique ([a-z0-9]+) identique pour les documents et les requêtes, sans stemming, lemmatisation ni suppression de mots vides. Les chaînes vides retournent [].
Modèle booléen (src/boolean_model.py) : index inversé (terme -> ensemble de doc_id), opérateurs AND (intersection), OR (union) et NOT évalué par rapport à l'univers complet des documents du corpus (univers - ensemble), avec gestion des parenthèses et priorité des opérateurs (NOT > AND > OR). Les termes absents correspondent à un ensemble vide.
Mesures de similarité (src/similarity.py) : implémentations from scratch de Jaccard, Dice, produit scalaire, norme L2 et similarité cosinus. Convention choisie : 1.0 lorsque deux ensembles sont vides pour Jaccard et Dice ; 0.0 pour le cosinus lorsqu'au moins un vecteur est nul.
Modèle vectoriel TF-IDF (src/vector_space_model.py) : fréquence brute $\text{TF}(t, d)$, $\text{IDF}(t) = \log(N / \text{df}(t))$ (logarithme naturel), poids $\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$ et classement par similarité cosinus. Comparaison effectuée avec TfidfVectorizer de scikit-learn (en documentant les différences de formule d'IDF/lissage).
Modèle BM25 (src/bm25.py) : implémentation from scratch avec $\text{IDF}(t) = \log\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$, étude des paramètres $k_1$ (saturation de la fréquence de terme) et $b$ (normalisation par la longueur du document relative à avgdl), et prise en compte répétée des occurrences multiples d'un terme dans la requête.
Règle de tri déterministe (src/ranking.py) : tri par score décroissant puis identifiant de document croissant (doc_id) en cas d'égalité.
# Structure du dépôt :
data/corpus.csv : collection de documents de référence (D1 à D8).
src/preprocessing.py : fonction commune de prétraitement textuel.
src/boolean_model.py : index inversé, opérations ensemblistes et évaluateur de requêtes booléennes.
src/similarity.py : mesures Jaccard, Dice et Cosinus from scratch.
src/vector_space_model.py : modèle vectoriel TF-IDF from scratch et classement par cosinus.
src/bm25.py : statistiques du corpus, score BM25 from scratch et classement selon $k_1$ et $b$.
src/ranking.py : tri déterministe des scores et extraction des top-k documents.
tests/ : tests unitaires couvrant les cas nominaux et les cas limites (test_boolean_model.py, test_similarity.py, test_vector_space_model.py, test_bm25.py).
notebooks/TP3_experiments.ipynb : expérimentations, validations et visualisations important les modules de src/.
report/results/ : exports CSV (similarity_results.csv, tfidf_results.csv, bm25_parameter_comparison.csv).
requirements.txt : dépendances Python nécessaires.
