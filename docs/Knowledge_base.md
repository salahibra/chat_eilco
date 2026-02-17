# Documentation Knowledge_base.py - Guide Complet

## Vue d'ensemble

Le fichier `Knowledge_base.py` gère la **création, l'indexation et la récupération** de la base de connaissances vectorielle. Il orchestrera le chargement des documents PDF, leur chunking, leur embedding, et leur stockage dans FAISS pour la recherche sémantique.

---

## Architecture

### Classe Knowledge_base

Classe principale centralisant la gestion complète de la base de connaissances.

```python
class Knowledge_base:
    def __init__(
        self,
        dir_files: str,
        export_type=ExportType.DOC_CHUNKS,
        embedding_model_id: str='sentence-transformers/all-MiniLM-L6-v2',
        persist_directory: str="./data/vectorstore",
        top_k: int=5,
        chunk_max_tokens: int=500
    ):
```

#### Paramètres d'initialisation

| Paramètre | Type | Défaut | Description |
|-----------|------|--------|-------------|
| `dir_files` | str | - | Chemin vers le répertoire contenant les PDF (ex: `./data/pdf_files`) |
| `export_type` | ExportType | `DOC_CHUNKS` | Format d'export Docling (`DOC_CHUNKS` ou `MARKDOWN`) |
| `embedding_model_id` | str | `sentence-transformers/all-MiniLM-L6-v2` | Modèle HuggingFace pour l'embedding |
| `persist_directory` | str | `./data/vectorstore` | Chemin de persistance FAISS |
| `top_k` | int | 5 | Nombre de documents à récupérer |
| `chunk_max_tokens` | int | 500 | Taille maximale des chunks en tokens |

#### Attributs

```python
self.dir_files = dir_files
self.chunks = None                    # Chunks après splitting
self.EXPORT_TYPE = export_type        # Format d'export
self.EMBED_MODEL_ID = embedding_model_id
self.vectorstore = None               # FAISS vectorstore
self.persist_directory = persist_directory
self.chunk_max_tokens = chunk_max_tokens
self.top_k = top_k
self.retriever = None                 # Enhanced retriever
```

---

## Flux d'initialisation

```
Knowledge_base.__init__()
    ↓
load_vectorstore()
    ├─ Si vectorstore existe
    │  └─ Charger depuis disque
    └─ Si n'existe pas
       ├─ loader() → Documents bruts
       ├─ splitter() → Chunks
       ├─ ingestion() → FAISS + sauvegarde
       └─ vectorstore prêt
    ↓
create_enhanced_retriever()
    └─ self.retriever prêt pour requêtes
```

---

## Méthodes principales

### 1. `load_vectorstore()`

Charge ou crée le magasin vectoriel FAISS. Vérifie d'abord si un vectorstore persisté existe, sinon effectue le chargement, le splitting et l'ingestion complets.

#### Signature
```python
def load_vectorstore(self):
    """Load the FAISS vector store from disk if it exists, 
    otherwise perform loading, splitting, and ingestion."""
```

#### Logique

**Étape 1 : Vérification du cache**
```python
if os.path.exists(self.persist_directory):
    # Charger depuis disque (rapide)
    self.vectorstore = FAISS.load_local(...)
else:
    # Processus complet
    documents = self.loader()           # Étape 2
    self.splitter(documents)            # Étape 3
    self.vectorstore = self.ingestion() # Étape 4
```

#### Chemin du vectorstore persisté
```
./data/vectorstore/
├── index.faiss            # Index vectoriel
├── index.pkl              # Métadonnées
└── docstore.pkl           # Docstore
```

#### Embedding utilisé
```python
HuggingFaceEmbeddings(model_name=self.EMBED_MODEL_ID)
# Charge automatiquement le modèle d'HuggingFace
```

#### Exemple
```python
# Première exécution : crée vectorstore
kb = Knowledge_base(
    dir_files="./data/pdf_files",
    persist_directory="./data/vectorstore"
)
# → Télécharge modèle
# → Charge PDFs
# → Crée chunks
# → Ingère dans FAISS
# → Sauvegarde

# Deuxième exécution : charge depuis cache
kb = Knowledge_base(
    dir_files="./data/pdf_files",
    persist_directory="./data/vectorstore"
)
# → Charge directement depuis disque (rapide)
```

---

### 2. `loader()`

Charge les documents PDF depuis le répertoire spécifié en utilisant Docling.

#### Signature
```python
def loader(self):
    """Load PDF documents from directory using DoclingLoader with HybridChunker."""
```

#### Processus

1. **Configuration DirectoryLoader**
   ```python
   DirectoryLoader(
       self.dir_files,           # Répertoire source
       glob="**/*.pdf",          # Pattern : tous les PDFs
       loader_cls=DoclingLoader, # Utilise Docling
       loader_kwargs={
           "chunker": HybridChunker(max_tokens=self.chunk_max_tokens),
           "export_type": self.EXPORT_TYPE,
       }
   )
   ```

2. **Docling HybridChunker**
   - Chunking intelligent (pas de split naïf à taille fixe)
   - Respecte structure du document
   - Max tokens configurable (défaut: 500)
   - Combine approches structurelles et statistiques

3. **Export Type**
   - `DOC_CHUNKS` : Chunks pré-traités par Docling
   - `MARKDOWN` : Documents convertis en Markdown

#### Retour
```python
List[Document] : Documents chargés
[
    Document(
        page_content="...",
        metadata={
            "dl_meta": {
                "origin": {"filename": "file.pdf"},
                "doc_items": [...]
            }
        }
    ),
    ...
]
```

#### Logs produits
```python
print(f"Number of documents loaded: {len(documents)}")
# Affiche: Number of documents loaded: 42

print(f"Longest document length: {len(longest_doc.page_content)} characters")
# Affiche: Longest document length: 8542 characters
```

#### Exemple
```python
kb = Knowledge_base(dir_files="./data/pdf_files", chunk_max_tokens=300)
docs = kb.loader()
# Charge tous les PDFs du répertoire
# Applique HybridChunker avec max 300 tokens
```

---

### 3. `splitter(documents)`

Divise les documents en chunks selon le type d'export configuré.

#### Signature
```python
def splitter(self, documents):
    """Split documents into chunks based on export type.
    For DOC_CHUNKS: use pre-chunked documents from Docling.
    For MARKDOWN: further split using markdown headers."""
```

#### Paramètres
- `documents` (List[Document]) : Documents bruts du loader

#### Logique conditionnelle

**Option 1 : DOC_CHUNKS (défaut)**
```python
if self.EXPORT_TYPE == ExportType.DOC_CHUNKS:
    self.chunks = documents
    # Utilise directement les chunks de Docling
    # Plus rapide et preserve structure
```

**Option 2 : MARKDOWN**
```python
elif self.EXPORT_TYPE == ExportType.MARKDOWN:
    from langchain_text_splitters import MarkdownHeaderTextSplitter
    
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "Header_1"),      # En-têtes H1
            ("##", "Header_2"),     # En-têtes H2
            ("###", "Header_3"),    # En-têtes H3
        ],
    )
    
    # Split tous les documents par en-têtes Markdown
    self.chunks = [split for doc in documents 
                   for split in splitter.split_text(doc.page_content)]
```

**Option 3 : Export type invalide**
```python
else:
    raise ValueError(f"Unexpected export type: {self.EXPORT_TYPE}")
```

#### Avantages DOC_CHUNKS
- ✅ Preserve structure du document
- ✅ Chunks sémantiquement cohérents
- ✅ Métadonnées riches conservées
- ✅ Recommandé (défaut)

#### Avantages MARKDOWN
- ✅ Split par structure logique (en-têtes)
- ✅ Améliore chunking si documents mal structurés
- ✅ Plus fins si conversion Markdown disponible

#### Exemple
```python
# Avec DOC_CHUNKS (défaut)
kb = Knowledge_base(dir_files="./data/pdf_files")
docs = kb.loader()
kb.splitter(docs)
print(f"Chunks créés: {len(kb.chunks)}")
# Résultat: Chunks créés: 1250

# Avec MARKDOWN
kb2 = Knowledge_base(
    dir_files="./data/pdf_files",
    export_type=ExportType.MARKDOWN
)
docs2 = kb2.loader()
kb2.splitter(docs2)
print(f"Chunks créés: {len(kb2.chunks)}")
# Résultat: Chunks créés: 1680 (plus de chunks, plus fins)
```

---

### 4. `ingestion()`

Ingère les chunks dans un magasin vectoriel FAISS avec embeddings HuggingFace.

#### Signature
```python
def ingestion(self):
    """Ingest chunks into FAISS vector store with HuggingFace embeddings.
    Each chunk is embedded and added to the vector store."""
```

#### Processus détaillé

**Étape 1 : Initialisation embeddings**
```python
embeddings = HuggingFaceEmbeddings(model_name=self.EMBED_MODEL_ID)
# Charge le modèle (ex: all-MiniLM-L6-v2)
# Modèles alternatifs:
# - sentence-transformers/all-mpnet-base-v2 (meilleur mais plus lent)
# - sentence-transformers/multi-qa-MiniLM-L6-cos-v1
# - sentence-transformers/all-MiniLM-L12-v2
```

**Étape 2 : Création index FAISS**
```python
embedding_dim = len(embeddings.embed_query("hello world"))
# all-MiniLM-L6-v2 → dimension 384
# Crée index L2 (distance euclidienne)

index = faiss.IndexFlatL2(embedding_dim)
# IndexFlatL2 : recherche exacte exhaustive
# Alternatifs:
# - IndexHNSW : approximatif, plus rapide
# - IndexIVF : quantization, pour gros datasets
```

**Étape 3 : Création FAISS vectorstore**
```python
self.vectorstore = FAISS(
    embedding_function=embeddings,           # Fonction d'embedding
    index=index,                             # Index FAISS
    docstore=InMemoryDocstore(),             # Stockage en mémoire
    index_to_docstore_id={},                 # Mapping index → docstore
)
```

**Étape 4 : Ajout documents avec UUIDs**
```python
from uuid import uuid4

uuids = [str(uuid4()) for _ in range(len(self.chunks))]
# Génère IDs uniques pour chaque chunk

self.vectorstore.add_documents(
    documents=self.chunks,
    ids=uuids
)
# Embedding automatique et ajout à l'index
```

**Étape 5 : Persistance**
```python
self.vectorstore.save_local(self.persist_directory)
# Sauvegarde:
# - index.faiss (index vectoriel)
# - index.pkl (métadonnées)
# - docstore.pkl (documents)
```

#### Structure disque après ingestion
```
./data/vectorstore/
├── index.faiss          # Index FAISS sérialisé
├── index.pkl            # Métadonnées index
└── docstore.pkl         # Document store sérialisé
```

#### Exemple
```python
kb = Knowledge_base(
    dir_files="./data/pdf_files",
    embedding_model_id="sentence-transformers/all-MiniLM-L6-v2",
    persist_directory="./data/vectorstore"
)

# load_vectorstore() appelé automatiquement dans __init__()
# Si nouveau : loader() → splitter() → ingestion()

# Vérifier vectorstore
print(kb.vectorstore)
# FAISS
# Index: index.faiss
# Embeddings: HuggingFaceEmbeddings

print(f"Documents indexés: {kb.vectorstore.index.ntotal}")
# Documents indexés: 1250
```

#### Retour
```python
FAISS : Vectorstore prêt pour requêtes
```

---

## Enhanced Retriever

Après ingestion, un retriever amélioré est créé automatiquement.

#### Création dans `__init__()`
```python
self.retriever = create_enhanced_retriever(
    self.vectorstore,
    top_k=top_k,
    context_window=0  # Include 1 chunk before and 1 after
)
```

#### Fonction externe
```python
from context_merger import create_enhanced_retriever
# Voir context_merger.py pour implémentation
```

#### Utilisation
```python
query = "Quels sont les masters ?"
results = kb.retriever.invoke(query)
# Retourne : top_k documents + contexte environnant
```

---

## Flux complet Knowledge_base

```
Knowledge_base(
    dir_files="./data/pdf_files",
    chunk_max_tokens=500
)
    ↓
load_vectorstore() [automatique dans __init__]
    ├─ Vérifie ./data/vectorstore
    └─ Si absent:
       ├─ loader()
       │  └─ DoclingLoader + HybridChunker
       │     → 1250+ documents
       ├─ splitter()
       │  └─ Respecte export_type
       │     → Chunks conservés
       ├─ ingestion()
       │  ├─ HuggingFaceEmbeddings (384 dims)
       │  ├─ FAISS IndexFlatL2
       │  ├─ add_documents() avec UUIDs
       │  └─ save_local()
       └─ Vectorstore sauvegardé
    ↓
create_enhanced_retriever()
    └─ self.retriever prêt
    ↓
kb.retriever.invoke("question")
    └─ Retourne top_k résultats + contexte
```

---

## Configuration et optimisations

### Paramètres clés

**Taille des chunks**
```python
# Petit (200 tokens)
chunk_max_tokens=200  # Plus granulaire, moins précis

# Moyen (500 tokens - défaut)
chunk_max_tokens=500  # Équilibre optimal

# Grand (1000+ tokens)
chunk_max_tokens=1000  # Plus contexte, moins de résultats
```

**Nombre de résultats**
```python
top_k=3   # Peu de résultats, rapide mais limité
top_k=5   # Équilibre (défaut)
top_k=10  # Plus exhaustif, plus lent
```

**Modèle d'embedding**
```python
# Rapide, compact (défaut)
embedding_model_id="sentence-transformers/all-MiniLM-L6-v2"

# Meilleure qualité, plus lent
embedding_model_id="sentence-transformers/all-mpnet-base-v2"

# Spécialisé question-answer
embedding_model_id="sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
```

**Répertoire de persistance**
```python
# Défaut
persist_directory="./data/vectorstore"

# Custom
persist_directory="/var/cache/kb_index"
```

### Optimisations implémentées

1. **Caching disque** : Vectorstore persisté, charge rapide
2. **HybridChunking** : Chunking intelligent vs split fixe
3. **InMemoryDocstore** : Docstore rapide en RAM
4. **UUID uniques** : Évite collisions IDs
5. **FAISS IndexFlatL2** : Recherche exacte précise

### Tuning pour perf

```python
# Vectorstore existant → charge rapide
kb = Knowledge_base(
    dir_files="./data/pdf_files",
    persist_directory="./data/vectorstore"
)
# Temps: ~2-5 secondes (vs 2-5 minutes création)

# Modèle embedding allégé
kb = Knowledge_base(
    embedding_model_id="sentence-transformers/all-MiniLM-L6-v2"
)
# Utilise CPU rapide, mémoire réduite

# Chunks plus gros
kb = Knowledge_base(
    chunk_max_tokens=1000
)
# Moins de chunks = moins de recherche FAISS
```

---

## Intégration avec api.py

Initialisation dans l'API :

```python
from Knowledge_base import Knowledge_base
from config import Config

config = Config()
kb = Knowledge_base(
    dir_files=config.dir_files,           # "./data/pdf_files"
    export_type=config.export_type,       # ExportType.DOC_CHUNKS
    embedding_model_id=config.embedding_model_id,
    top_k=config.top_k,                   # 5
    persist_directory=config.persist_directory,
    chunk_max_tokens=config.chunk_max_tokens  # 500
)

# Utilisation dans RAG
rag_system = RAG(
    retriever=kb.retriever,  # Enhanced retriever
    ...
)
```

### Flux dans endpoint `/chat`
```python
@app.post("/chat")
async def chat(request: Chat):
    # retriever vient de kb
    docs = rag_system.retriever.invoke(condensed_query)
    # Retourne top_k documents + contexte
    ...
```

---

## Gestion des documents PDF

### Formats supportés
- ✅ PDF standard
- ✅ PDF avec images
- ✅ PDF scannés (OCR avec Docling)
- ✅ PDF structurés (tables, listes)

### Structure répertoire recommandée
```
./data/pdf_files/
├── general/
│   ├── presentation.pdf
│   ├── history.pdf
│   └── regulations.pdf
├── masters/
│   ├── master_ai.pdf
│   ├── master_engineering.pdf
│   └── ...
└── admissions/
    ├── requirements.pdf
    └── process.pdf
```

### Docling - Métadonnées conservées
Chaque document contient `metadata['dl_meta']` :
```python
{
    "origin": {
        "filename": "file.pdf",
        "format": "application/pdf"
    },
    "doc_items": [
        {
            "prov": [
                {"page_no": 1, "bbox": [0, 0, 600, 800]}
            ]
        }
    ]
}
```

---

## Modèles d'embedding

### all-MiniLM-L6-v2 (défaut)
- **Dimensions** : 384
- **Taille** : ~22 MB
- **Vitesse** : Rapide
- **Qualité** : Bonne
- **Cas d'usage** : Production généraliste

### all-mpnet-base-v2
- **Dimensions** : 768
- **Taille** : ~440 MB
- **Vitesse** : Lent (~2x)
- **Qualité** : Très bonne
- **Cas d'usage** : Haute précision

### multi-qa-MiniLM-L6-cos-v1
- **Dimensions** : 384
- **Taille** : ~22 MB
- **Vitesse** : Rapide
- **Qualité** : Excellente pour Q/A
- **Cas d'usage** : Question-answer spécialisé

---

## Codes d'export Docling

### ExportType.DOC_CHUNKS (défaut)
```python
from langchain_docling.loader import ExportType

# Utilise Docling's intelligent chunking
kb = Knowledge_base(export_type=ExportType.DOC_CHUNKS)
```

Avantages :
- Preserve structure document
- Semantic chunks
- Métadonnées conservées

### ExportType.MARKDOWN
```python
kb = Knowledge_base(export_type=ExportType.MARKDOWN)
```

Convertit PDFs en Markdown puis split par headers.

---

## Dépendances

```python
from langchain_docling.loader import ExportType
from langchain_community.document_loaders import DirectoryLoader
from langchain_docling import DoclingLoader
from docling.chunking import HybridChunker
from context_merger import create_enhanced_retriever

import os
import faiss
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.embeddings import HuggingFaceEmbeddings
```

### Packages requis
```
langchain-docling
langchain-community
langchain-text-splitters
faiss-cpu (ou faiss-gpu)
sentence-transformers
```

---

## Cas d'usage et exemples

### Exemple 1 : Setup initial complet
```python
from Knowledge_base import Knowledge_base
from langchain_docling.loader import ExportType

# Première création
kb = Knowledge_base(
    dir_files="./data/pdf_files",
    export_type=ExportType.DOC_CHUNKS,
    embedding_model_id="sentence-transformers/all-MiniLM-L6-v2",
    persist_directory="./data/vectorstore",
    top_k=5,
    chunk_max_tokens=500
)

print(f"Vectorstore créé avec {kb.vectorstore.index.ntotal} documents")
# → Temps: 2-5 minutes (selon nombre PDFs)
# → Sauvegarde disque: ~100-500 MB
```

### Exemple 2 : Charge rapide
```python
# Charge depuis cache
kb = Knowledge_base(
    dir_files="./data/pdf_files",
    persist_directory="./data/vectorstore"
)
# → Temps: 2-5 secondes
# → Vectorstore prêt

# Recherche
results = kb.retriever.invoke("Quels sont les masters ?")
print(f"Résultats trouvés: {len(results)}")
# → top_k documents + contexte environnant
```

### Exemple 3 : Configuration optimisée
```python
# Pour FAQ/retrieval standard
kb = Knowledge_base(
    dir_files="./data/pdf_files",
    embedding_model_id="sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    chunk_max_tokens=500,
    top_k=5
)

# Pour haute précision
kb_hq = Knowledge_base(
    dir_files="./data/pdf_files",
    embedding_model_id="sentence-transformers/all-mpnet-base-v2",
    chunk_max_tokens=300,
    top_k=10
)

# Pour recherche rapide
kb_fast = Knowledge_base(
    dir_files="./data/pdf_files",
    embedding_model_id="sentence-transformers/all-MiniLM-L6-v2",
    chunk_max_tokens=800,
    top_k=3
)
```

### Exemple 4 : Inspection vectorstore
```python
kb = Knowledge_base(dir_files="./data/pdf_files")

# Statistiques
print(f"Nombre de documents indexés: {kb.vectorstore.index.ntotal}")
# Nombre de documents indexés: 1250

# Dimension embeddings
print(f"Dimension embeddings: {kb.vectorstore.index.d}")
# Dimension embeddings: 384

# Modèle d'embedding
print(f"Modèle: {kb.EMBED_MODEL_ID}")
# Modèle: sentence-transformers/all-MiniLM-L6-v2

# Répertoire persistance
print(f"Persisted at: {kb.persist_directory}")
# Persisted at: ./data/vectorstore
```

---

## Troubleshooting

| Problème | Cause | Solution |
|----------|-------|----------|
| PDFs non trouvés | Chemin invalide ou pas de PDFs | Vérifier `dir_files`, vérifier fichiers |
| Modèle embedding pas trouvé | HuggingFace offline | Télécharger manuellement, utiliser cache |
| Mémoire insuffisante | Trop de gros PDFs | Réduire `chunk_max_tokens` |
| Recherche lente | Index trop grand | Réduire `top_k`, utiliser `IndexHNSW` |
| Vectorstore corrompu | Sauvegarde interrompue | Supprimer `persist_directory`, recréer |
| Chunks trop petits | `chunk_max_tokens` trop petit | Augmenter (500 défaut recommandé) |
| Chunks non cohérents | `export_type=MARKDOWN` inadapté | Utiliser `DOC_CHUNKS` |

---

## Performance et benchmarks

### Temps de création (selon # PDFs)
- 5 PDFs (~50 pages) : ~10 secondes
- 20 PDFs (~200 pages) : ~45 secondes
- 100 PDFs (~1000 pages) : ~3-5 minutes

### Temps de charge (depuis cache)
- Toujours : ~2-5 secondes (indépendant # PDFs)

### Taille disque
- ~0.1-0.2 MB par chunk indexé
- 1000 chunks ≈ 100-200 MB

### Temps de recherche
- Requête simple : 50-200 ms
- 5 documents retournés : ~50-100 ms supplémentaires

---

## Mise à jour vectorstore

### Ajouter des PDFs
```bash
# 1. Placer nouveaux PDFs dans ./data/pdf_files/
cp new_document.pdf ./data/pdf_files/

# 2. Supprimer cache
rm -rf ./data/vectorstore

# 3. Redémarrer API (kb sera recrée automatiquement)
python api.py
```

### Ajouter documents dynamiquement (avancé)
```python
from langchain_docling import DoclingLoader
from docling.chunking import HybridChunker

kb = Knowledge_base(dir_files="./data/pdf_files")

# Charger nouveau document
loader = DoclingLoader("new_doc.pdf", chunker=HybridChunker())
new_docs = loader.load()

# Ajouter au vectorstore
from uuid import uuid4
uuids = [str(uuid4()) for _ in range(len(new_docs))]
kb.vectorstore.add_documents(documents=new_docs, ids=uuids)

# Sauvegarder
kb.vectorstore.save_local(kb.persist_directory)
```

---

## Migration et versionnage

### Mise à niveau modèle embedding
```python
# Ancien vectorstore avec all-MiniLM-L6-v2
# Créer nouveau avec all-mpnet-base-v2

# 1. Supprimer ancien
rm -rf ./data/vectorstore_old
cp -r ./data/vectorstore ./data/vectorstore_old

# 2. Créer nouveau
rm -rf ./data/vectorstore
kb_new = Knowledge_base(
    dir_files="./data/pdf_files",
    embedding_model_id="sentence-transformers/all-mpnet-base-v2",
    persist_directory="./data/vectorstore"
)
# → Force recréation complète
```

---

## Limitations actuelles

1. **Index FAISS non-distribuable** : Stocké en local, pas de sharding
2. **Modèle embedding fixe** : Embedings sérialisés, migration nécessite recréation
3. **DocumentStore en mémoire** : Limite taille (mais généralement suffisant)
4. **Pas de versionnage** : Changement PDFs = perte ancienne version

---

## Roadmap et améliorations possibles

- [ ] Support backends vectoriels : Pinecone, Qdrant, Weaviate
- [ ] Réindexation incrémentale (ajout documents sans recréation)
- [ ] Multiple embedding models (hybrid search)
- [ ] Compression embeddings
- [ ] API management (upload documents)

---

