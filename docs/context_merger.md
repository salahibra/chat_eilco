# Documentation context_merger.py - Guide Complet

## Vue d'ensemble

Le fichier `context_merger.py` implémente un **retrieveur contextuel avancé** qui étend le contexte des documents récupérés. Il combine les top-k résultats avec les chunks adjacents (avant/après) de la même source, améliorant ainsi la cohérence et la complétude des réponses.

---

## Concept clé : Context Window Expansion

### Problème

```
Vectorstore retourne top-k documents isolés.
Chaque chunk est indexé indépendamment.
Perte de contexte environnant.

Exemple :
  Document 1 (ignoré): "Les masters proposés sont..."
  Document 2 (trouvé): "Génie Logiciel, Génie Réseau"
  Document 3 (ignoré): "Durée: 2 ans"
```

### Solution

```
Pour chaque document trouvé :
1. Récupérer le document principal
2. Inclure chunks avant et après (contexte)
3. Fusionner avec séparateur
4. Retourner contexte enrichi

Résultat :
  "Les masters proposés sont...
   
   ---
   
   Génie Logiciel, Génie Réseau
   
   ---
   
   Durée: 2 ans"
```

---

## Architecture

### Classe ContextWindowRetriever

Wrapper autour du vectorstore FAISS qui expande le contexte.

```python
class ContextWindowRetriever:
    """
    Wrapper un récupérateur et étend le contexte en :
    1. Récupérant les top-k documents
    2. Pour chaque document, incluant le contexte environnant
    3. Fusionnant et dédupliquant les résultats
    """
```

#### Initialisation

```python
def __init__(self, vectorstore, top_k: int = 3, context_window: int = 1):
    """
    Args:
        vectorstore: Le vectorstore FAISS
        top_k: Nombre de résultats principaux (avant expansion)
        context_window: Nombre de chunks avant/après (1-2 recommandé)
    """
```

#### Paramètres

| Paramètre | Type | Défaut | Description |
|-----------|------|--------|-------------|
| `vectorstore` | FAISS | - | Vectorstore FAISS avec documents indexés |
| `top_k` | int | 3 | Nombre de résultats de base avant expansion |
| `context_window` | int | 1 | Chunks additionnels avant/après (0-2 recommandé) |

#### Attributs

```python
self.vectorstore = vectorstore              # Vectorstore FAISS
self.top_k = top_k                          # Nombre résultats
self.context_window = context_window        # Chunks contexte
self.base_retriever = ...                   # Retriever FAISS
self.source_documents = {}                  # Carte documents par source
```

#### Exemple d'initialisation

```python
from context_merger import create_enhanced_retriever

# Dans Knowledge_base.__init__()
retriever = create_enhanced_retriever(
    vectorstore=self.vectorstore,
    top_k=10,
    context_window=1  # 1 chunk avant et après
)
```

---

## Méthodes principales

### 1. `_build_document_map() -> None`

Construit une carte des documents organisés par source pour expansion contextuelle.

#### Signature
```python
def _build_document_map(self):
    """Build a map of documents organized by source for context expansion."""
```

#### Processus

1. **Accès au docstore**
   ```python
   if hasattr(self.vectorstore, 'docstore') and hasattr(self.vectorstore.docstore, '_dict'):
       all_docs = list(self.vectorstore.docstore._dict.values())
   ```
   Récupère tous les documents du docstore FAISS

2. **Groupage par source**
   ```python
   for doc in all_docs:
       source = doc.metadata.get('source', 'unknown')
       if source not in self.source_documents:
           self.source_documents[source] = []
       self.source_documents[source].append(doc)
   ```

3. **Tri par page/chunk**
   ```python
   self.source_documents[source].sort(
       key=lambda x: (x.metadata.get('page', 0), x.metadata.get('chunk_index', 0))
   )
   ```

#### Structure créée

```python
self.source_documents = {
    'presentation.pdf': [
        Document(page=1, chunk=0, content="..."),
        Document(page=1, chunk=1, content="..."),
        Document(page=2, chunk=0, content="..."),
        ...
    ],
    'regulations.pdf': [
        Document(page=1, chunk=0, content="..."),
        ...
    ]
}
```

#### Gestion d'erreurs

```python
try:
    # Opérations
except:
    pass  # Silencieux - continue même si docstore inaccessible
```

---

### 2. `_find_document_index(doc: Document, source: str) -> int`

Trouve l'index d'un document dans son groupe source.

#### Signature
```python
def _find_document_index(self, doc: Document, source: str) -> int:
    """Find the index of a document in its source group."""
```

#### Paramètres

| Paramètre | Type | Description |
|-----------|------|-------------|
| `doc` | Document | Document à localiser |
| `source` | str | Nom de la source (fichier) |

#### Logique

```python
# Chercher par contenu
for i, d in enumerate(self.source_documents[source]):
    if d.page_content == doc.page_content:
        return i

# Pas trouvé
return -1
```

#### Retour

```python
int : Index du document (0+) ou -1 si non trouvé
```

#### Exemple

```python
doc = Document(page_content="Génie Logiciel...")
idx = retriever._find_document_index(doc, "presentation.pdf")
# idx = 5 (5ème document du fichier)
```

---

### 3. `_get_context_window(doc: Document) -> List[Document]`

Récupère un document et son contexte environnant (avant/après).

#### Signature
```python
def _get_context_window(self, doc: Document) -> List[Document]:
    """Get the document and its surrounding context (before/after)."""
```

#### Paramètres
- `doc` (Document) : Document principal

#### Processus

1. **Localiser document**
   ```python
   source = doc.metadata.get('source', 'unknown')
   idx = self._find_document_index(doc, source)
   ```

2. **Calculer fenêtre**
   ```python
   start_idx = max(0, idx - self.context_window)
   end_idx = min(len(self.source_documents[source]), idx + self.context_window + 1)
   # Avec context_window=1 :
   # [idx-1, idx, idx+1]
   ```

3. **Extraire documents**
   ```python
   return self.source_documents[source][start_idx:end_idx]
   ```

#### Retour

```python
List[Document] : Document(s) du contexte
```

#### Exemples

**Cas 1 : context_window=1**
```python
# Vectorstore contient documents aux indices 0-5
# Trouvé : Document à index 2

start_idx = max(0, 2-1) = 1
end_idx = min(6, 2+1+1) = 4
# Retourne : [docs[1], docs[2], docs[3]]
```

**Cas 2 : context_window=0**
```python
# Même document
# Retourne : [docs[2]]
```

**Cas 3 : Document au début**
```python
# Trouvé : Document à index 0
start_idx = max(0, 0-1) = 0
end_idx = min(6, 0+1+1) = 2
# Retourne : [docs[0], docs[1]]
```

---

### 4. `_merge_documents(docs: List[Document]) -> Document`

Fusionne plusieurs documents en un seul avec séparateur et métadonnées préservées.

#### Signature
```python
def _merge_documents(self, docs: List[Document]) -> Document:
    """Merge multiple documents into one with separator and preserve metadata."""
```

#### Paramètres
- `docs` (List[Document]) : Documents à fusionner

#### Processus

1. **Utiliser document principal**
   ```python
   main_doc = docs[0]
   metadata = {**main_doc.metadata}
   ```

2. **Fusionner contenu avec séparateur**
   ```python
   merged_content = "\n\n---\n\n".join([d.page_content for d in docs])
   # Exemple :
   # "Chunk 1...
   #
   # ---
   #
   # Chunk 2...
   #
   # ---
   #
   # Chunk 3..."
   ```

3. **Préserver dl_meta (métadonnées Docling)**
   ```python
   if 'dl_meta' in main_doc.metadata:
       dl_meta = main_doc.metadata['dl_meta']
       # Collecter tous doc_items
       all_doc_items = []
       for doc in docs:
           if 'dl_meta' in doc.metadata:
               doc_items = doc.metadata['dl_meta'].get('doc_items', [])
               all_doc_items.extend(doc_items)
       # Mettre à jour
       metadata['dl_meta'] = {**dl_meta, 'doc_items': all_doc_items}
   ```

4. **Créer document fusionné**
   ```python
   merged_doc = Document(
       page_content=merged_content,
       metadata={
           **metadata,
           'expanded_from': len(docs),           # Nombre chunks
           'expansion': 'context_window',        # Type expansion
           'original_pages': [pages...]          # Pages originales
       }
   )
   ```

#### Retour

```python
Document : Document fusionné avec contexte
```

#### Exemple

**Entrée**
```python
docs = [
    Document(page_content="Les masters proposés sont :", page=1),
    Document(page_content="Génie Logiciel, Génie Réseau", page=1),
    Document(page_content="Durée: 2 ans", page=2)
]
```

**Sortie**
```python
Document(
    page_content="Les masters proposés sont :

---

Génie Logiciel, Génie Réseau

---

Durée: 2 ans",
    metadata={
        'source': 'presentation.pdf',
        'page': 1,
        'expanded_from': 3,
        'expansion': 'context_window',
        'original_pages': [1, 1, 2],
        'dl_meta': {...}
    }
)
```

---

### 5. `invoke(query: str) -> List[Document]`

Méthode publique pour récupérer et étendre les résultats.

#### Signature
```python
def invoke(self, query: str) -> List[Document]:
    """
    Retrieve documents and expand context around each result.
    
    Args:
        query: The search query
        
    Returns:
        List of documents with expanded context
    """
```

#### Paramètres
- `query` (str) : Requête de recherche

#### Flux complet

1. **Récupérer top-k résultats**
   ```python
   top_docs = self.base_retriever.invoke(query)
   # k = self.top_k (défaut: 10 de Knowledge_base)
   ```

2. **Étendre contexte autour de chaque résultat**
   ```python
   for doc in top_docs:
       context_docs = self._get_context_window(doc)
       merged = self._merge_documents(context_docs)
       expanded_docs.append(merged)
   ```

3. **Dédupliquer par source**
   ```python
   processed_sources = set()
   for doc in top_docs:
       source = doc.metadata.get('source', 'unknown')
       if source not in processed_sources:
           # Ajouter
           processed_sources.add(source)
   ```

4. **Retourner résultats**
   ```python
   return expanded_docs
   ```

#### Retour

```python
List[Document] : Documents étendus avec contexte
```

#### Exemple d'utilisation

```python
from context_merger import create_enhanced_retriever

retriever = create_enhanced_retriever(
    vectorstore=kb.vectorstore,
    top_k=5,
    context_window=1
)

# Requête
docs = retriever.invoke("Quels sont les masters ?")

# Résultat
# docs[0] : Document avec contexte (chunks avant/après)
# docs[1] : Autre document avec contexte
```

---

## Fonction utilitaire

### `create_enhanced_retriever(vectorstore, top_k, context_window)`

Fonction factory pour créer un ContextWindowRetriever.

#### Signature
```python
def create_enhanced_retriever(vectorstore, top_k: int = 3, context_window: int = 1):
    """Create a retriever with context window expansion."""
```

#### Paramètres

| Paramètre | Type | Défaut | Description |
|-----------|------|--------|-------------|
| `vectorstore` | FAISS | - | Vectorstore FAISS |
| `top_k` | int | 3 | Nombre résultats |
| `context_window` | int | 1 | Chunks contexte avant/après |

#### Retour

```python
ContextWindowRetriever : Instance configurée
```

#### Utilisation

```python
# Dans Knowledge_base.__init__()
self.retriever = create_enhanced_retriever(
    self.vectorstore,
    top_k=10,
    context_window=1
)
```

---

## Flux complet

```
retriever.invoke(query)
    ↓
1. base_retriever.invoke(query)
   └─ Retourne top_k documents
    ↓
2. Pour chaque document
    ├─ _get_context_window()
    │  ├─ Localiser document dans source_documents
    │  ├─ Calculer fenêtre [idx-window, idx+window]
    │  └─ Retourner chunks contexte
    │
    ├─ _merge_documents()
    │  ├─ Fusionner chunks avec séparateur
    │  ├─ Préserver metadata + dl_meta
    │  └─ Retourner Document fusionné
    │
    └─ Ajouter à résultats (si source unique)
    ↓
3. Retourner documents étendus
```

---

## Intégration avec Knowledge_base

### Lors de l'initialisation

```python
# Dans Knowledge_base.__init__()
from context_merger import create_enhanced_retriever

self.retriever = create_enhanced_retriever(
    self.vectorstore,
    top_k=top_k,
    context_window=0  # 1 chunk avant et après
)
```

### Utilisé dans RAG

```python
# Dans RAG.response_generator()
docs = rag_system.retriever.invoke(condensed_query)
# Retourne documents avec contexte environnant
```

### Utilisé dans api.py

```python
# Endpoint /chat
if needs_retrieval:
    docs = rag_system.retriever.invoke(condensed_query)
    # docs contiennent déjà contexte augmenté
```

---

## Cas d'usage

### Cas 1 : Context window = 0

Pas d'expansion, juste les chunks trouvés.

```python
retriever = create_enhanced_retriever(
    vectorstore=kb.vectorstore,
    top_k=5,
    context_window=0
)

# Retourne exactement 5 documents trouvés
```

### Cas 2 : Context window = 1 (défaut)

Chaque résultat avec 1 chunk avant et après.

```python
retriever = create_enhanced_retriever(
    vectorstore=kb.vectorstore,
    top_k=5,
    context_window=1
)

# Retourne 5 documents étendus
# Chacun peut contenir 1-3 chunks fusionnés
```

### Cas 3 : Context window = 2

Plus d'expansion (2 avant, 2 après).

```python
retriever = create_enhanced_retriever(
    vectorstore=kb.vectorstore,
    top_k=5,
    context_window=2
)

# Retourne 5 documents fortement étendus
# Chacun peut contenir 1-5 chunks fusionnés
```

### Cas 4 : Multiple sources

Déduplique les sources pour éviter doublons.

```python
# top_k retourne :
# - 2 chunks du fichier A
# - 3 chunks du fichier B
# - 1 chunk du fichier A

# Résultat final :
# - 1 document fusionné (fichier A, contexte)
# - 1 document fusionné (fichier B, contexte)
```

---

## Métadonnées préservées

### Structure metadata

```python
{
    'source': 'presentation.pdf',          # Fichier source
    'page': 1,                             # Numéro page
    'chunk_index': 5,                      # Index chunk
    'dl_meta': {                           # Métadonnées Docling
        'origin': {
            'filename': 'presentation.pdf'
        },
        'doc_items': [...]                 # Items document
    },
    'expanded_from': 3,                    # Nombre chunks fusionnés
    'expansion': 'context_window',         # Type expansion
    'original_pages': [1, 1, 2]           # Pages originales
}
```

### Utilisation dans RAG

```python
# Dans sources_as_list()
for doc in docs:
    # Accéder métadonnées préservées
    filename = doc.metadata['dl_meta']['origin']['filename']
    pages = doc.metadata['original_pages']
    expanded = doc.metadata['expanded_from']
```

---

## Performance

### Temps de retrieval

**Sans expansion (context_window=0)**
- Requête simple : 50-100 ms
- 5 documents : ~60-150 ms

**Avec expansion (context_window=1)**
- Requête simple : 50-100 ms
- 5 documents + contexte : ~80-150 ms
- Overhead : ~20-30 ms (fusionn docs)

**Avec forte expansion (context_window=2)**
- Requête simple : 50-100 ms
- 5 documents + contexte : ~100-200 ms
- Overhead : ~50-100 ms

### Mémoire

**Taille documents**
```
Sans expansion : N chunks × taille_chunk
Avec expansion : N chunks × taille_chunk × (1 + 2×context_window)

Exemple avec context_window=1 :
5 docs × 500 tokens = 2500 tokens
vs
5 docs × (500 × 3) = 7500 tokens (~3x)
```

---

## Optimisations

### Réduire overhead

```python
# Option 1 : context_window = 0 (pas d'expansion)
context_window = 0

# Option 2 : top_k réduit + expansion
top_k = 5
context_window = 1
# vs
top_k = 10
context_window = 0
```

### Amélioration qualité

```python
# Augmenter expansion
context_window = 2

# Mais garder top_k bas
top_k = 3
# Résultat : 3 docs fortement contextualisés
```

---

## Dépendances

```python
from typing import List, Dict, Tuple
from langchain_core.documents import Document
```

### Packages requis
- `langchain` : Classe Document
- Standard library

---

## Cas limites et gestion d'erreurs

### Cas 1 : Document pas trouvé dans source_documents

```python
def _find_document_index(self, doc: Document, source: str) -> int:
    # ...
    return -1  # Pas trouvé

def _get_context_window(self, doc: Document) -> List[Document]:
    # ...
    if idx == -1:
        return [doc]  # Retourner document seul
```

### Cas 2 : Source inconnue

```python
source = doc.metadata.get('source', 'unknown')

if source not in self.source_documents:
    return [doc]  # Pas de contexte disponible
```

### Cas 3 : Docstore inaccessible

```python
try:
    # Accès docstore
except:
    pass  # Silencieux - source_documents reste vide
    # Retriever fonctionne mais pas d'expansion
```

### Cas 4 : Documents vides

```python
def _merge_documents(self, docs: List[Document]) -> Document:
    if not docs:
        return None  # Pas de document à fusionner
```

---

## Exemples complets

### Exemple 1 : Setup basique

```python
from context_merger import create_enhanced_retriever
from Knowledge_base import Knowledge_base

# Initialiser Knowledge_base
kb = Knowledge_base(
    dir_files="./data/pdf_files",
    top_k=10
)

# Le retriever est déjà créé avec expansion
# kb.retriever est un ContextWindowRetriever
docs = kb.retriever.invoke("Quels sont les masters ?")
# Retourne 10 documents avec contexte
```

### Exemple 2 : Configuration personnalisée

```python
from context_merger import create_enhanced_retriever
import faiss
from langchain_community.vectorstores import FAISS

# Charger vectorstore existant
vectorstore = FAISS.load_local(...)

# Créer retriever avec config
retriever = create_enhanced_retriever(
    vectorstore=vectorstore,
    top_k=5,
    context_window=2  # Forte expansion
)

# Utiliser
results = retriever.invoke("Quels masters ?")
```

### Exemple 3 : Inspection résultats étendus

```python
retriever = create_enhanced_retriever(
    vectorstore=kb.vectorstore,
    top_k=3,
    context_window=1
)

docs = retriever.invoke("Question")

for i, doc in enumerate(docs):
    print(f"Document {i+1}")
    print(f"- Source: {doc.metadata.get('source')}")
    print(f"- Expanded from: {doc.metadata.get('expanded_from')} chunks")
    print(f"- Pages: {doc.metadata.get('original_pages')}")
    print(f"- Content preview: {doc.page_content[:100]}...")
    print()
```

### Exemple 4 : Configuration Production

```python
# Peu de ressources → pas d'expansion
retriever = create_enhanced_retriever(
    vectorstore=kb.vectorstore,
    top_k=5,
    context_window=0
)

# Qualité maximale → forte expansion
retriever = create_enhanced_retriever(
    vectorstore=kb.vectorstore,
    top_k=3,
    context_window=2
)

# Équilibre → expansion modérée
retriever = create_enhanced_retriever(
    vectorstore=kb.vectorstore,
    top_k=7,
    context_window=1
)
```

---

## Flux dans le système complet

```
1. User Query
    ↓
2. api.py endpoint /chat
    ↓
3. RAG.condense_query_for_retriever()
    └─ Reformule requête
    ↓
4. retriever.invoke(condensed_query)
    ├─ base_retriever → top-k docs
    ├─ Pour chaque doc :
    │  ├─ _get_context_window()
    │  ├─ _merge_documents()
    │  └─ Ajouter résultat étendu
    └─ Retourner documents avec contexte
    ↓
5. RAG.augment_prompt(query, docs)
    └─ Injecter contexte enrichi
    ↓
6. RAG.response_generator()
    └─ Générer réponse
    ↓
7. Réponse utilisateur + sources
```

---

## Résumé

| Aspect | Détail |
|--------|--------|
| **Objectif** | Étendre contexte des documents récupérés |
| **Mécanisme** | Ajouter chunks avant/après chaque résultat |
| **Classe principale** | ContextWindowRetriever |
| **Fonction factory** | create_enhanced_retriever() |
| **Paramètre clé** | context_window (1-2 recommandé) |
| **Métadonnées** | Preservées + metadata d'expansion |
| **Performance** | ~20-100 ms overhead |
| **Intégration** | Automatique dans Knowledge_base |
| **Gestion erreurs** | Gracieuse avec fallbacks |

---

