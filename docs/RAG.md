# Documentation RAG.py - Guide Complet

## Vue d'ensemble

Le fichier `RAG.py` implémente le système de **Génération Augmentée par Récupération** (Retrieval-Augmented Generation). Il gère l'intégration entre les documents récupérés et le modèle de langage pour générer des réponses contextualisées.

---

## Architecture

### Classe RAG

Classe principale centralisant l'ensemble de la logique RAG.

```python
class RAG:
    def __init__(
        self,
        model_api_url: str = "http://localhost:8080/v1/chat/completions",
        model_name: str = "mistral",
        retriever = None,
        prompt = None
    ):
```

#### Paramètres d'initialisation

| Paramètre | Type | Défaut | Description |
|-----------|------|--------|-------------|
| `model_api_url` | str | `http://localhost:8080/v1/chat/completions` | URL de l'API LLM (ex: llama.cpp) |
| `model_name` | str | `mistral` | Nom du modèle utilisé |
| `retriever` | object | None | Récupérateur de documents (FAISS) |
| `prompt` | str | None | Template du prompt système |

#### Attributs

```python
self.vectorstore = None        # Magasin vectoriel (FAISS)
self.Model_API_URL = model_api_url
self.Model_NAME = model_name
self.retriever = retriever      # Récupérateur
self.prompt = prompt            # Template du prompt
```

---

## Méthodes principales

### 1. `augment_prompt(query: str, relevant_docs: str = None) -> str`

Enrichit le prompt avec le contexte des documents récupérés, en respectant la limite de tokens.

#### Signature
```python
def augment_prompt(self, query: str, relevant_docs: str = None):
    """Augment prompt with context, limiting to max tokens."""
```

#### Paramètres
- `query` (str) : Question de l'utilisateur
- `relevant_docs` (list, optional) : Documents récupérés contenant `page_content`

#### Logique
1. **Pas de documents** : Retourne un prompt simple
   ```
   prompt.format(context="", question=query)
   ```

2. **Avec documents** : Accumule les documents tant que la limite n'est pas atteinte
   - Limite par défaut : **120 000 tokens** (≈ 92 000 mots)
   - Estimation : 1 mot ≈ 1.3 tokens
   - Truncature du dernier document pour respecter la limite

#### Exemple
```python
rag = RAG(retriever=retriever, prompt=prompt_template)

# Documents récupérés
docs = [
    {"page_content": "L'EILCO est une école..."},
    {"page_content": "Les masters offerts..."}
]

# Augmentation
augmented = rag.augment_prompt(
    query="Quels sont les masters ?",
    relevant_docs=docs
)
# Résultat: Prompt avec contexte injecté
```

#### Retour
```python
str : Prompt augmenté formaté avec {context} et {question}
```

---

### 2. `condense_query_for_retriever(user_query: str, chat_history: List[dict] = None) -> str`

Reformule la requête utilisateur en tenant compte du contexte conversationnel pour améliorer la récupération documentaire.

#### Signature
```python
def condense_query_for_retriever(
    self,
    user_query: str,
    chat_history: List[dict] = None
) -> str:
```

#### Paramètres
- `user_query` (str) : Question actuelle
- `chat_history` (List[dict], optional) : Historique conversationnel
  ```python
  [
      {"role": "user", "content": "Quels sont les masters ?"},
      {"role": "assistant", "content": "Les masters de l'EILCO..."}
  ]
  ```

#### Logique

**Cas 1 : Pas d'historique**
- Retourne la requête originale

**Cas 2 : Requête dépendante du contexte**
- Détecte les patterns : "et pour...", "et de...", "et les..."
- Requête courte (≤5 mots) avec "?" ou "et"
- Utilise 5 derniers messages pour plus de contexte

**Cas 3 : Requête standard**
- Utilise les 3 derniers messages

#### Exemple d'utilisation

```python
# Contexte conversationnel
hist = [
    {"role": "user", "content": "Quels sont les masters à l'EILCO ?"},
    {"role": "assistant", "content": "L'EILCO propose plusieurs masters..."}
]

# Nouvelle requête courte et dépendante
condensed = rag.condense_query_for_retriever(
    user_query="Et pour Génie Logiciel ?",
    chat_history=hist
)
# Résultat: "Quels sont les détails du master Génie Logiciel à l'EILCO ?"
```

#### Processus interne
1. Construit le contexte conversationnel
2. Crée un prompt de condensation
3. Envoie au LLM : `condense_prompt`
4. Récupère la requête reformulée

#### Retour
```python
str : Requête reformulée et complète
     Ou requête originale en cas d'erreur
```

#### Payload LLM
```json
{
    "model": "mistral",
    "messages": [
        {
            "role": "system",
            "content": "Tu es un assistant qui reformule les questions..."
        },
        {
            "role": "user",
            "content": "Prompt de condensation"
        }
    ],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": false
}
```

---

### 3. `response_generator(prompt: str, chat_history: List[dict] = None) -> dict`

Génère une réponse en utilisant le LLM avec le prompt augmenté et l'historique conversationnel.

#### Signature
```python
def response_generator(
    self,
    prompt: str,
    chat_history: List[dict] = None
):
```

#### Paramètres
- `prompt` (str) : Prompt augmenté (contexte + question)
- `chat_history` (List[dict], optional) : Historique des 6 derniers messages

#### Flux de traitement

1. **Préparation des messages**
   - Inclut jusqu'aux 6 derniers messages de l'historique
   - Ajoute le prompt système
   - Ajoute le prompt utilisateur augmenté

2. **Construction du payload**
   ```python
   {
       "model": self.Model_NAME,
       "messages": [
           {"role": "system", "content": "Tu es ChatEILCO, l'assistant..."},
           # + historique (max 6 messages)
           {"role": "user", "content": augmented_prompt}
       ],
       "max_tokens": 2048,
       "temperature": 0.1,
       "stream": false
   }
   ```

3. **Appel au LLM**
   - POST à `model_api_url` (llama.cpp par défaut)
   - Timeout implicite

#### Exemple
```python
# Prompt augmenté avec contexte
augmented = "Context: ...\n\nQuestion: Quels sont les masters ?"

response = rag.response_generator(
    prompt=augmented,
    chat_history=hist
)

# Résultat
# {
#     "choices": [
#         {
#             "message": {
#                 "content": "Les masters de l'EILCO sont..."
#             }
#         }
#     ]
# }
```

#### Retour
```python
dict : Réponse complète du LLM (format llama.cpp)
{
    "choices": [
        {
            "message": {
                "content": "..."
            }
        }
    ]
}
```

---

### 4. `sources_as_list(docs) -> List[dict]`

Transforme les documents récupérés en liste structurée avec métadonnées.

#### Signature
```python
def sources_as_list(self, docs) -> List[str]:
```

#### Paramètres
- `docs` : Documents retournés par le retriever (LangChain)

#### Structure d'extraction des métadonnées

```
Document structure:
├── page_content
└── metadata
    └── dl_meta
        ├── origin
        │   └── filename
        └── doc_items (liste)
            └── [0]
                └── prov (liste)
                    └── [0]
                        └── page_no
```

#### Exemple
```python
docs = [
    {
        "page_content": "L'EILCO est une école d'ingénieur...",
        "metadata": {
            "dl_meta": {
                "origin": {"filename": "presentation.pdf"},
                "doc_items": [
                    {
                        "prov": [{"page_no": 1}]
                    }
                ]
            }
        }
    }
]

sources = rag.sources_as_list(docs)
# Résultat:
# [
#     {
#         "Filename": "presentation.pdf",
#         "Page": 1,
#         "Content": "L'EILCO est une école..."
#     }
# ]
```

#### Traitement

1. **Clipping du contenu**
   - Limite : 500 caractères
   - Ajoute "..." si truncaturé

2. **Extraction métadonnées**
   - Nom du fichier dans `dl_meta.origin.filename`
   - Numéro de page dans `dl_meta.doc_items[0].prov[0].page_no`
   - Gestion robuste des erreurs (valeurs par défaut : "unknown")

3. **Gestion d'erreurs**
   - Try/except sur toutes les extractions
   - Valeurs par défaut si clés manquantes

#### Retour
```python
List[dict] : 
[
    {
        "Filename": str,
        "Page": str | int,
        "Content": str (≤500 chars)
    },
    ...
]
```

---

### 5. `clip_text(text: str, max_length: int = 100) -> str`

Utility pour limiter la longueur d'un texte.

#### Signature
```python
def clip_text(self, text: str, max_length: int = 100) -> str:
```

#### Exemple
```python
clipped = rag.clip_text("Texte très long...", max_length=50)
# Résultat: "Texte très long..."
```

---

## Flux complet RAG

```
1. Utilisateur pose une question
    ↓
2. condense_query_for_retriever()
   - Reformulation avec contexte conversationnel
    ↓
3. retriever.invoke(condensed_query)
   - Récupération des documents pertinents
    ↓
4. augment_prompt(query, docs)
   - Injection du contexte documentaire
   - Respect de la limite de tokens (120K)
    ↓
5. response_generator(augmented_prompt, chat_history)
   - Appel au LLM
   - Inclusion de l'historique (max 6 messages)
    ↓
6. sources_as_list(docs)
   - Formatage des sources pour réponse
    ↓
7. Retour (réponse + sources)
```

---

## Intégration avec api.py

Le système RAG est initialisé au démarrage de l'API :

```python
# Dans api.py
config = Config()
kb = Knowledge_base(...)

rag_system = RAG(
    model_api_url=config.llm_api_url,
    model_name=config.llm_name,
    retriever=kb.retriever,
    prompt=config.prompt
)
```

### Utilisation dans l'endpoint `/chat`

```python
@app.post("/chat")
async def chat(request: Chat):
    # 1. Récupération historique
    hist = get_history(request.session_id)
    
    # 2. Condensation de requête
    condensed = rag_system.condense_query_for_retriever(
        request.message,
        chat_history=hist
    )
    
    # 3. Récupération documents
    docs = rag_system.retriever.invoke(condensed)
    
    # 4. Augmentation prompt
    augmented = rag_system.augment_prompt(request.message, docs)
    
    # 5. Génération réponse
    response = rag_system.response_generator(augmented, chat_history=hist)
    
    # 6. Formatage sources
    sources = rag_system.sources_as_list(docs)
    
    return QueryResponse(
        query=request.message,
        answer=answer,
        sources=sources
    )
```

---

## Configuration

### Paramètres modifiables

**URL et nom du LLM**
```python
rag = RAG(
    model_api_url="http://localhost:8080/v1/chat/completions",  # llama.cpp
    model_name="mistral"
)
```

**Limite de contexte**
```python
max_context_tokens = 120000  # Ligne 24 dans augment_prompt()
```

**Longueur de clipping**
```python
max_length = 500  # Dans sources_as_list() ligne 107
max_length = 100  # Dans clip_text()
```

**Paramètres de génération**
```python
# Dans response_generator()
"max_tokens": 2048       # Limite de réponse
"temperature": 0.1       # Contrôle de la créativité (0.0-1.0)
```

**Paramètres de condensation**
```python
# Dans condense_query_for_retriever()
"max_tokens": 256        # Limite pour requête condensée
"temperature": 0.0       # Déterministe
```

---

## Gestion des erreurs

### condense_query_for_retriever()
```python
try:
    # Appel LLM
    response = requests.post(...)
except Exception as e:
    print(f"Error condensing query: {str(e)}")
    return user_query  # Retour requête originale
```

### response_generator()
- Lance une exception en cas de problème réseau
- Gestion côté `api.py` (HTTPException 500)

### sources_as_list()
- Try/except robuste sur extraction métadonnées
- Valeurs par défaut : "unknown"

---

## Cas d'usage particuliers

### Requête sans historique
```python
rag.condense_query_for_retriever("Quels sont les masters ?")
# Retourne: "Quels sont les masters ?"
```

### Requête de suivi courte
```python
hist = [
    {"role": "user", "content": "Quels sont les masters ?"},
    {"role": "assistant", "content": "..."}
]

rag.condense_query_for_retriever("Et pour Génie Logiciel ?", chat_history=hist)
# Retourne requête complète intégrant le contexte
```

### Nombreux documents
```python
# augment_prompt() gère automatiquement
# - Accumulation jusqu'à 120K tokens
# - Truncature du dernier document
# - Séparation par "\n\n"
```

---

## Dépendances

```python
from typing import List
import requests
import json
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
```

---

## Performance et optimisations

### Optimisations implémentées

1. **Token budgeting** : Limite 120K pour contexte
2. **Query condensation** : Améliore la récupération documentaire
3. **Chat history pruning** : Limite à 6 messages derniers
4. **Temperature control** : 0.1 pour réponses cohérentes
5. **Metadata extraction robuste** : Gestion gracieuse des erreurs

### Points de tuning

```python
# Augmenter contexte (plus lent mais plus précis)
max_context_tokens = 150000

# Réduire température pour déterminisme
"temperature": 0.05

# Plus de tokens de réponse
"max_tokens": 4096

# Augmenter nombre de messages historique
# Modifier dans api.py: limit=10 au lieu de 6
```

---

## Logs et débogage

Logs générés par RAG :
```
condense_query_for_retriever():
  - "Error condensing query: ..."

response_generator():
  - Erreurs réseau

sources_as_list():
  - Silencieux (gestion d'erreurs)
```

Logs côté `api.py` :
```
print(f"Requête condensée pour le récupérateur : {condensed_query}")
print(f"Récupéré {len(docs)} documents pertinents...")
```

---

## Exemples complets

### Exemple 1 : Cycle complet
```python
from RAG import RAG
from Knowledge_base import Knowledge_base

# Initialisation
kb = Knowledge_base(dir_files="data/pdf_files", top_k=3)
rag = RAG(
    model_api_url="http://localhost:8080/v1/chat/completions",
    model_name="mistral",
    retriever=kb.retriever,
    prompt="Context: {context}\n\nQuestion: {question}"
)

# Requête
query = "Quels sont les prérequis ?"
hist = [
    {"role": "user", "content": "Quels sont les masters ?"},
    {"role": "assistant", "content": "Les masters..."}
]

# 1. Condensation
condensed = rag.condense_query_for_retriever(query, chat_history=hist)

# 2. Récupération
docs = rag.retriever.invoke(condensed)

# 3. Augmentation
augmented = rag.augment_prompt(query, relevant_docs=docs)

# 4. Génération
response = rag.response_generator(augmented, chat_history=hist)
answer = response['choices'][0]['message']['content']

# 5. Sources
sources = rag.sources_as_list(docs)

print(f"Réponse: {answer}")
print(f"Sources: {sources}")
```

### Exemple 2 : Requête sans récupération
```python
# Prompt simple sans contexte
simple_prompt = rag.prompt.format(context="", question="Bonjour")
response = rag.response_generator(simple_prompt)
```

---

## Migration et mises à jour

### À partir de v1.0.0

**Nouvelles méthodes**:
- `condense_query_for_retriever()` : Reformulation intelligente

**Paramètres implicites** :
- Chat history pruning (6 messages max) dans `response_generator()`
- Token budgeting dans `augment_prompt()` (120K tokens)

---

## Troubleshooting

| Problème | Cause | Solution |
|----------|-------|----------|
| Requête LLM échoue | LLM API offline | Vérifier `model_api_url` et llama.cpp |
| Sources vides | Métadonnées absentes | Vérifier `dl_meta` structure |
| Réponse générique | Contexte trop petit | Augmenter `max_context_tokens` |
| Réponse incohérente | Temperature trop haute | Réduire de 0.1 à 0.05 |
| Condensation échoue | LLM timeout | Augmenter timeout (ligne 84) |

