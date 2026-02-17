# Documentation config.py - Guide Complet

## Vue d'ensemble

Le fichier `config.py` centralise tous les paramètres de configuration du système RAG ChatEILCO. Il définit les chemins d'accès, les modèles, les prompts et les paramètres LLM de manière centralisée.

---

## Architecture

### Classe Config

Classe principale contenant tous les paramètres de configuration.

```python
class Config:
    def __init__(self):
```

Tous les paramètres sont définis lors de l'initialisation dans le constructeur.

---

## Attributs de configuration

### Chemins d'accès (Path Management)

#### `dir_files` : str
Chemin vers le répertoire contenant les fichiers PDF.

```python
self.dir_files = str(backend_dir / "data" / "pdf_files")
```

**Valeur** : `{project_root}/backend/data/pdf_files`

**Utilisation** : Passé à `Knowledge_base` pour charger les documents

**Exemple**
```python
config = Config()
print(config.dir_files)
# /home/salah/rag/chat_eilco/backend/data/pdf_files
```

---

#### `persist_directory` : str
Chemin vers le répertoire de persistance du vectorstore FAISS.

```python
self.persist_directory = str(backend_dir / "data" / "vectorstore")
```

**Valeur** : `{project_root}/backend/data/vectorstore`

**Utilisation** : Passé à `Knowledge_base` pour sauvegarder/charger le vectorstore

**Structure créée**
```
./backend/data/vectorstore/
├── index.faiss
├── index.pkl
└── docstore.pkl
```

---

### Configuration Embedding (Knowledge_base)

#### `embedding_model_id` : str
Modèle HuggingFace utilisé pour générer les embeddings.

```python
self.embedding_model_id = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
```

**Valeur** : `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`

**Caractéristiques**
- **Multilingue** : Support français, anglais, et 50+ langues
- **Dimension** : 768
- **Taille** : ~430 MB
- **Vitesse** : Bonne qualité/vitesse
- **Cas d'usage** : Excellent pour contenu multilingue

**Utilisation** : Passé à `Knowledge_base` pour initialiser embeddings

**Exemple d'utilisation**
```python
from langchain_community.embeddings import HuggingFaceEmbeddings

config = Config()
embeddings = HuggingFaceEmbeddings(model_name=config.embedding_model_id)
# Charge le modèle multilingue
```

---

#### `export_type` : ExportType
Type d'export utilisé lors du chargement des documents avec Docling.

```python
self.export_type = ExportType.DOC_CHUNKS
```

**Valeur** : `ExportType.DOC_CHUNKS`

**Description**
- Utilise le chunking intelligent de Docling
- Preserve la structure des documents
- Respecte les limites sémantiques
- Recommandé pour documents structurés

**Alternative**
```python
self.export_type = ExportType.MARKDOWN  # Split par headers Markdown
```

**Utilisation** : Passé à `Knowledge_base` pour configurer le splitting

---

#### `chunk_max_tokens` : int
Taille maximale en tokens pour chaque chunk créé par Docling HybridChunker.

```python
self.chunk_max_tokens = 512  # Augmenté pour plus de contexte par chunk
```

**Valeur** : `512`

**Caractéristiques**
- Chunks de taille moyenne
- Équilibre entre contexte et granularité
- 512 tokens ≈ 400-500 mots

**Utilisation** : Passé à `Knowledge_base` pour configurer HybridChunker

**Formule d'ajustement**
```python
# Chunk plus petits (plus granulaire)
chunk_max_tokens = 256   # ≈ 200 mots

# Chunk moyen (défaut)
chunk_max_tokens = 512   # ≈ 400 mots

# Chunk plus gros (plus de contexte)
chunk_max_tokens = 1024  # ≈ 800 mots
```

---

#### `top_k` : int
Nombre de documents à récupérer lors d'une recherche.

```python
self.top_k = 10
```

**Valeur** : `10`

**Caractéristiques**
- Récupère les 10 documents les plus pertinents
- Plus élevé = plus exhaustif mais plus lent
- Utilisé par le retriever FAISS

**Utilisation** : Passé à `Knowledge_base` pour initialiser le retriever

**Ajustement selon contexte**
```python
self.top_k = 3   # Résultats ciblés, rapide
self.top_k = 5   # Équilibre (défaut ancien)
self.top_k = 10  # Exhaustif (défaut actuel)
self.top_k = 20  # Très exhaustif
```

---

### Configuration RAG et LLM

#### `llm_name` : str
Nom du modèle LLM utilisé.

```python
self.llm_name = "mistral"
```

**Valeur** : `mistral`

**Description**
- Modèle utilisé par llama.cpp
- Mistral 7B : petite version, rapide
- Peut être remplacé par `mistral-large`, `neural-chat`, etc.

**Utilisation** : Passé à `RAG` pour identifier le modèle

**Exemples de modèles llama.cpp**
```python
self.llm_name = "mistral"          # 7B
self.llm_name = "mistral-large"    # Version grande
self.llm_name = "neural-chat"      # Spécialisé conversation
self.llm_name = "orca-mini"        # Petit et rapide
```

---

#### `llm_api_url` : str
URL de l'API LLM (llama.cpp ou compatible OpenAI).

```python
self.llm_api_url = os.getenv("LLM_API_URL", "http://127.0.0.1:8080/v1/chat/completions")
```

**Valeur par défaut** : `http://127.0.0.1:8080/v1/chat/completions`

**Comportement**
- Lit d'abord la variable d'environnement `LLM_API_URL`
- Fallback : `http://127.0.0.1:8080/v1/chat/completions`
- Format compatible OpenAI API

**Configuration via variable d'environnement**
```bash
# Avant de lancer l'API
export LLM_API_URL="http://localhost:8080/v1/chat/completions"
python api.py

# Ou en ligne
LLM_API_URL="http://remote-server:8080/v1/chat/completions" python api.py
```

**Exemples de URLs**
```python
# Local (défaut)
"http://127.0.0.1:8080/v1/chat/completions"

# Réseau local
"http://192.168.1.100:8080/v1/chat/completions"

# Serveur distant
"http://api.company.com:8080/v1/chat/completions"

# HTTPS
"https://api.company.com/v1/chat/completions"
```

**Utilisation** : Passé à `RAG` pour appels au LLM

---

### Configuration Prompts

#### `prompt` : PromptTemplate
Template du prompt utilisé pour le RAG.

```python
self.prompt = PromptTemplate.from_template(get_rag_prompt())
```

**Valeur** : Chargée depuis `eilco_prompts.get_rag_prompt()`

**Format**
```
Context: {context}

Question: {question}

Réponse:
```

**Variables disponibles**
- `{context}` : Documents récupérés
- `{question}` : Question de l'utilisateur

**Utilisation** : Passé à `RAG` pour augmenter les prompts

**Exemple d'utilisation**
```python
from config import Config

config = Config()
prompt_template = config.prompt

# Remplissage du template
augmented_prompt = prompt_template.format(
    context="Contexte documentaire...",
    question="Quelle est votre question ?"
)
```

---

#### `assistant_role` : str
Rôle/persona de l'assistant ChatEILCO.

```python
self.assistant_role = "default"
```

**Valeur** : `"default"`

**Options disponibles**
- `"default"` : Assistant généraliste standard
- `"academic"` : Ton académique
- `"student_support"` : Support étudiants
- `"career"` : Orientation professionnelle
- `"technical_support"` : Support technique

**Utilisation** : Passé à `get_system_prompt()` pour adapter le ton

**Exemple**
```python
from config import Config

config = Config()
# config.assistant_role == "default"

system_prompt = config.system_prompt
# Prompt système adapté au rôle sélectionné
```

---

#### `system_prompt` : str
Prompt système définissant le rôle et les instructions de l'assistant.

```python
self.system_prompt = get_system_prompt(self.assistant_role)
```

**Valeur** : Chargée dynamiquement depuis `eilco_prompts.get_system_prompt(role)`

**Contenu typique**
```
Tu es ChatEILCO, l'assistant virtuel de l'EILCO.
Réponds toujours en français.
Sois courtois et professionnel.
...
```

**Utilisation** : Passé à `RAG.response_generator()` pour adapter le LLM

---

### Informations de l'établissement

#### `school_info` : dict
Informations générales sur l'établissement EILCO.

```python
self.school_info = SCHOOL_INFO
```

**Valeur** : Importée depuis `eilco_prompts.SCHOOL_INFO`

**Utilisation**
- Contexte pour les réponses
- Informations par défaut si non trouvé dans vectorstore
- Reference pour validation réponses

**Exemple**
```python
config = Config()
print(config.school_info)
# {
#     "name": "EILCO",
#     "location": "...",
#     "founded": "...",
#     ...
# }
```

---

### Configuration du QueryRouter

#### `use_query_router` : bool
Active/désactive le routeur intelligent de requêtes.

```python
self.use_query_router = True
```

**Valeur** : `True` (activé)

**Comportement**
- **True** : Utilise `QueryRouter` pour classifier requêtes
  - Détermine si récupération nécessaire
  - Améliore pertinence réponses
- **False** : Récupère toujours documents
  - Plus simple
  - Plus coûteux en ressources

**Utilisation** : Passé à `api.py` pour initialiser le router

**Impact sur flux**
```python
# Avec router activé
if config.use_query_router:
    query_router = QueryRouter(...)
    routing_result = query_router.route(query)
    needs_retrieval = routing_result["needs_retrieval"]

# Récupération conditionnelle
if needs_retrieval:
    docs = retriever.invoke(query)
```

---

### Configuration FastAPI

#### `port` : int
Port sur lequel l'API FastAPI écoute.

```python
self.port = 8000
```

**Valeur** : `8000`

**Utilisation** : Passé à `uvicorn.run()` pour démarrage serveur

**Configuration serveur**
```python
# Dans api.py
uvicorn.run(
    "api:app",
    host="0.0.0.0",
    port=config.port,  # 8000
    reload=True
)
```

**URLs accessibles**
```
http://localhost:8000           # Chat endpoint
http://localhost:8000/health    # Health check
http://localhost:8000/docs      # Swagger UI
```

**Modification du port**
```python
# Dans config.py
self.port = 3000  # Changer port

# Ou via variable d'environnement (custom)
# À implémenter si nécessaire
```

---

## Gestion des chemins

### Calcul relatif au fichier Config

```python
config_dir = Path(__file__).resolve().parent
# /home/salah/rag/chat_eilco/backend/src

backend_dir = config_dir.parent
# /home/salah/rag/chat_eilco/backend
```

**Avantage** : Chemins basés sur localisation du fichier, pas sur cwd (current working directory)

**Impact**
```bash
# API lancée depuis n'importe quel répertoire
cd /home/salah
python rag/chat_eilco/backend/src/api.py
# → Chemins résolus correctement

cd /tmp
python /home/salah/rag/chat_eilco/backend/src/api.py
# → Chemins résolus correctement
```

---

## Flux d'initialisation dans l'API

```python
# Dans api.py
config = Config()

# Utilisation des paramètres
kb = Knowledge_base(
    dir_files=config.dir_files,
    export_type=config.export_type,
    embedding_model_id=config.embedding_model_id,
    persist_directory=config.persist_directory,
    top_k=config.top_k,
    chunk_max_tokens=config.chunk_max_tokens
)

rag_system = RAG(
    model_api_url=config.llm_api_url,
    model_name=config.llm_name,
    retriever=kb.retriever,
    prompt=config.prompt
)

if config.use_query_router:
    query_router = QueryRouter(
        llm_api_url=config.llm_api_url,
        llm_name=config.llm_name
    )

uvicorn.run(
    "api:app",
    host="0.0.0.0",
    port=config.port
)
```

---

## Variables d'environnement

### LLM_API_URL

**Nom** : `LLM_API_URL`

**Défaut** : `http://127.0.0.1:8080/v1/chat/completions`

**Utilisation** :
```python
self.llm_api_url = os.getenv("LLM_API_URL", "http://127.0.0.1:8080/v1/chat/completions")
```

**Configuration**
```bash
# Export (Linux/Mac)
export LLM_API_URL="http://192.168.1.100:8080/v1/chat/completions"
python api.py

# Inline
LLM_API_URL="http://remote:8080/v1/chat/completions" python api.py

# Docker
docker run -e LLM_API_URL="http://llm-server:8080/v1/chat/completions" ...
```

---

## Dépendances

```python
from langchain_docling.loader import ExportType
from langchain_core.prompts import PromptTemplate
from eilco_prompts import get_rag_prompt, get_system_prompt, SCHOOL_INFO
import os
from pathlib import Path
```

### Modules importés

- **ExportType** : Types d'export Docling
- **PromptTemplate** : Template de prompts LangChain
- **eilco_prompts** : Prompts personnalisés EILCO
- **os** : Variables d'environnement
- **pathlib.Path** : Gestion chemins

---

## Paramètres modifiables

### Pour tuning performance

```python
# Réduction consommation mémoire
chunk_max_tokens = 256  # Chunks plus petits
top_k = 5              # Moins de résultats

# Augmentation qualité
chunk_max_tokens = 1024  # Plus de contexte par chunk
top_k = 15              # Plus de résultats

# Mode rapide
top_k = 3
use_query_router = False
```

### Pour déploiement

```python
# Désactiver router en production (simple)
use_query_router = False

# Changer port
port = 80  # Port HTTP standard

# Spécifier URL LLM distant
llm_api_url = "http://llm-server.company.com:8080/v1/chat/completions"
```

### Pour changement modèle embedding

```python
# Modèle multilingue (défaut)
embedding_model_id = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# Modèle français spécialisé
embedding_model_id = "distiluse-base-multilingual-cased-v2"

# Modèle plus rapide
embedding_model_id = "sentence-transformers/all-MiniLM-L6-v2"
```

---

## Exemples d'utilisation

### Exemple 1 : Configuration par défaut
```python
from config import Config

config = Config()

# Tous les paramètres prêts
print(f"LLM API: {config.llm_api_url}")
print(f"Port: {config.port}")
print(f"Top-K: {config.top_k}")
print(f"Chunk size: {config.chunk_max_tokens}")
```

### Exemple 2 : Utilisation dans Knowledge_base
```python
from config import Config
from Knowledge_base import Knowledge_base

config = Config()

kb = Knowledge_base(
    dir_files=config.dir_files,
    export_type=config.export_type,
    embedding_model_id=config.embedding_model_id,
    persist_directory=config.persist_directory,
    top_k=config.top_k,
    chunk_max_tokens=config.chunk_max_tokens
)
```

### Exemple 3 : Utilisation dans RAG
```python
from config import Config
from RAG import RAG
from Knowledge_base import Knowledge_base

config = Config()
kb = Knowledge_base(
    dir_files=config.dir_files,
    embedding_model_id=config.embedding_model_id,
    top_k=config.top_k
)

rag = RAG(
    model_api_url=config.llm_api_url,
    model_name=config.llm_name,
    retriever=kb.retriever,
    prompt=config.prompt
)

# Utilisation
query = "Quels sont les masters ?"
condensed = rag.condense_query_for_retriever(query)
```

### Exemple 4 : Configuration LLM distant
```bash
# Avant lancement API
export LLM_API_URL="http://192.168.1.100:8080/v1/chat/completions"

# Puis
python api.py

# Ou modifier config.py directement
# self.llm_api_url = "http://192.168.1.100:8080/v1/chat/completions"
```

---

## Structure fichier config.py

```python
from langchain_docling.loader import ExportType
from langchain_core.prompts import PromptTemplate
from eilco_prompts import get_rag_prompt, get_system_prompt, SCHOOL_INFO
import os
from pathlib import Path

class Config:
    def __init__(self):
        # === Gestion des chemins ===
        config_dir = Path(__file__).resolve().parent
        backend_dir = config_dir.parent
        
        # === Paths Knowledge_base ===
        self.dir_files = str(backend_dir / "data" / "pdf_files")
        self.persist_directory = str(backend_dir / "data" / "vectorstore")
        
        # === Knowledge_base Parameters ===
        self.embedding_model_id = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
        self.export_type = ExportType.DOC_CHUNKS
        self.chunk_max_tokens = 512
        self.top_k = 10
        
        # === RAG Parameters ===
        self.llm_name = "mistral"
        self.llm_api_url = os.getenv("LLM_API_URL", "http://127.0.0.1:8080/v1/chat/completions")
        self.prompt = PromptTemplate.from_template(get_rag_prompt())
        
        # === Assistant Configuration ===
        self.assistant_role = "default"
        self.system_prompt = get_system_prompt(self.assistant_role)
        self.school_info = SCHOOL_INFO
        
        # === Query Router ===
        self.use_query_router = True
        
        # === FastAPI ===
        self.port = 8000
```

---

## Référence complète des attributs

| Attribut | Type | Valeur | Utilisation |
|----------|------|--------|-------------|
| `dir_files` | str | `./backend/data/pdf_files` | Knowledge_base |
| `persist_directory` | str | `./backend/data/vectorstore` | Knowledge_base |
| `embedding_model_id` | str | `paraphrase-multilingual-mpnet-base-v2` | Knowledge_base |
| `export_type` | ExportType | `DOC_CHUNKS` | Knowledge_base |
| `chunk_max_tokens` | int | 512 | Knowledge_base |
| `top_k` | int | 10 | Knowledge_base |
| `llm_name` | str | `mistral` | RAG |
| `llm_api_url` | str | `http://127.0.0.1:8080/v1/chat/completions` | RAG |
| `prompt` | PromptTemplate | Template EILCO | RAG |
| `assistant_role` | str | `default` | Prompts |
| `system_prompt` | str | Prompt système | RAG |
| `school_info` | dict | Info EILCO | Contexte |
| `use_query_router` | bool | True | API |
| `port` | int | 8000 | FastAPI |

---

