# 📊 Documentation d'Évaluation du Système RAG

---

# 1️. Structure des Fichiers
```bash
curr_dir
│
├── benchmarks
│
└── dataset
    ├── final.json
    └── final_norm.json
```

###  `final.json`

Fichier brut contenant les données issues des différentes expérimentations.
Chaque entrée peut avoir une structure différente (format variable selon les tests).

###  `final_norm.json`

Fichier **normalisé**, utilisé pour l'évaluation.
Chaque entrée possède une structure homogène, ce qui permet un benchmarking automatique.

---

# 2️. Structure d'une Entrée du Dataset Normalisé

Exemple :
```json
{
    "question": "...",
    "context": "...",
    "answer": "...",
    "ground_truth": "...",
    "source_chunks": [...],
    "metadata": {...}
}
```

### 🔎 Description des Champs

* **question** : Question envoyée au système.
* **context** : Contexte source issu du document original.
* **answer** : Réponse générée lors de la création du dataset.
* **ground_truth** : Réponse de référence utilisée pour l'évaluation.
* **source_chunks** : Liste des chunks considérés comme sources correctes.
* **metadata** :

  * `num_context_chunks` : Nombre de chunks sources
  * `question_type` : Type de question (ex: factual)
  * `difficulty` : Niveau de difficulté
  * `language` : Langue

---

# 3️. Exécution du Benchmark

Commande :
```bash
python get_metrics
```

Les résultats sont automatiquement sauvegardés dans le dossier :
```
benchmarks/
```

⚠️ Les images générées (graphes) sont écrasées à chaque nouvelle exécution.

---

# 4️. Paramètres Configurables

Dans le script :
```python
API_URL = "http://localhost:8000/chat"
SESSION_ID = "benchmark-session"
benchmark_folder = 'benchmarks'  
TEST_NUM = 1
DATASET_PATH = "dataset/final_norm.json"
```

### 🔹 API_URL

URL de l'API qui reçoit les requêtes et retourne les réponses.

Le script attend un format de réponse JSON suivant :
```json
{
    "query": "...",
    "answer": "...",
    "sources": [
        {
            "page_content": "...",
            "source": "..."
        },
        .
        .
    ]
}
```

---

# 5️. Dataset Single-Hop (Explication)

Le dataset est **single-hop**.

### Qu'est-ce qu'un dataset single-hop ?

Une question *single-hop* est une question dont la réponse peut être trouvée dans **un seul document ou un seul chunk source**.

Contrairement au *multi-hop*, il n'est pas nécessaire de combiner plusieurs sources pour répondre.

Dans notre cas :

* Chaque question possède une seule source correcte.
* On vérifie simplement si cette source apparaît parmi les sources récupérées par le système.


# 6️. Métriques Utilisées

Pour chaque question, nous stockons :
```python
{
    "question": query,
    "gt": gt,
    "pred": pred,
    "type": t,
    "hit": hit(...),
    "f1 (generation)": ...,
    "rouge_l (generation)": ...,
    "recall@k (retrieval)": ...,
    "precision@k (retrieval)": ...,
    **semantic_scores,
}
```


# 7️. Explication des Métriques

##  A. Métriques de Génération

### 1️. F1 (generation)

Basé sur le recouvrement de tokens entre :

* `pred` (réponse générée)
* `ground_truth`

Formule :

[
F1 = \frac{2 × (precision × recall)}{precision + recall}
]

* **Precision** = proportion de mots corrects dans la prédiction
* **Recall** = proportion de mots de la vérité terrain retrouvés

---

### 2️. ROUGE-L

Mesure la similarité basée sur la **plus longue sous-séquence commune** (LCS).

Elle capture :

* Similarité structurelle
* Similarité de formulation

Score entre 0 et 1.

---

## B. Métriques de Recherche (Retrieval)

### 1️. Hit

Vérifie si la source correcte apparaît dans les sources récupérées :

```math

Hit = 1 \quad si \quad source\_gold \in sources\_retrieved

\\
Sinon :


Hit = 0

```
---

### 2️. Recall@k
```math

Recall@k = \frac{\text{Sources correctes récupérées}}{\text{Sources correctes totales}}

```
Dans un dataset single-hop :

* Il n'y a qu'une seule source correcte
* Le recall est donc binaire (0 ou 1)

---

### 3️. Precision@k
```math
Precision@k = \frac{\text{Sources correctes récupérées}}{\text{Total sources récupérées}}

```
il n'y a qu'une seule source correcte récupérée donc la precision sera faible

## C. Similarité Sémantique

Nous utilisons deux modèles SentenceTransformers :
```python
models = {
    "paraphrase-multilingual-MiniLM-L12-v2",
    "all-mpnet-base-v2"
}
```

### Calcul :

1. Encodage de `pred` et `ground_truth`
2. Calcul de la similarité cosinus.

# 8️. Moyenne de Similarité Sémantique

Après calcul des similarités pour chaque modèle, nous calculons :
```python
semantic_similarity_mean
```

qui correspond à :
```math

\frac{Sim_{MiniLM} + Sim_{MPNet}}{2}

```
Cela permet :

* De réduire le biais d'un seul modèle
* D'obtenir une estimation plus robuste
* De lisser les variations spécifiques à une architecture

---

Le dataset étant **single-hop**, l'évaluation de retrieval reste simple et interprétable.
