# Documentation API ChatEILCO - Guide Rapide

## Démarrage rapide

### Lancer l'API
```bash
python api.py
```

Par défaut, l'API est accessible sur `http://localhost:8000`

---

## Architecture du système

L'API repose sur plusieurs composants interconnectés :

- **FastAPI** : Framework web exposant les endpoints
- **Knowledge_base** : Gestion de la base de connaissances vectorielle (voir `Knowledge_base.py`)
- **RAG** : Système de génération augmentée par récupération (voir `RAG.py`)
- **QueryRouter** : Classification et routage intelligent des requêtes (voir `query_router.py`)
- **SQLite** : Persistance de l'historique conversationnel
- **Config** : Centralisation des paramètres (voir `config.py`)

---

## Endpoints

### POST `/chat`

Point d'entrée pour les conversations. Gère automatiquement l'historique et la récupération de documents.

**Requête** :
```json
{
    "session_id": "user-123",
    "message": "Votre question ici"
}
```

**Réponse** :
```json
{
    "query": "Votre question",
    "answer": "La réponse générée",
    "sources": [
        {
            "page_content": "Extrait du document...",
            "source": "nom_fichier.pdf"
        }
    ]
}
```

**Notes** :
- Le `session_id` permet de maintenir le contexte conversationnel
- Les `sources` sont vides si la requête ne nécessite pas de récupération

### GET `/health`

Vérifier si l'API fonctionne et si la base de connaissances est chargée.

### GET `/`

Point d'entrée racine listant les endpoints disponibles.

---

## Flux de traitement
```
1. Requête utilisateur (session_id + message)
    ↓
2. Récupération historique conversationnel
   - Limite : 6 derniers messages
    ↓
3. Routage intelligent (si activé)
   - Classification de la requête
   - Détermination du besoin de récupération
    ↓
4. Condensation de la requête
   - Reformulation tenant compte du contexte
   - Résolution des références (pronoms, etc.)
    ↓
5. Récupération de documents (conditionnelle)
   - Invocation du retriever avec requête condensée
   - Top-k documents les plus pertinents
    ↓
6. Augmentation du prompt
   - Injection du contexte documentaire
   - Ou prompt simple si pas de récupération
    ↓
7. Génération de la réponse
   - Appel au LLM avec prompt augmenté
    ↓
8. Sauvegarde dans l'historique
    ↓
9. Retour de la réponse structurée
```

---

## Gestion de l'historique conversationnel

### Base de données SQLite

**Fichier** : `chat_eilco.db` (créé automatiquement)

**Schéma de la table messages** :
```sql
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    role TEXT,
    content TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)
```

### Fonctions principales

**`init_db()`**
- Initialise la base de données au démarrage
- Crée la table si elle n'existe pas

**`save_message(session_id, role, content)`**
- Sauvegarde un message dans l'historique
- `role` : "user" ou "assistant"

**`get_history(session_id, limit=6)`**
- Récupère les derniers messages d'une session
- Retourne : `[{"role": "...", "content": "..."}, ...]`
- Tronque les réponses assistant à 50 caractères


---

## Routage intelligent

Le `QueryRouter` analyse chaque requête pour déterminer si une récupération de documents est nécessaire (voir `query_router.py`).

**Sortie du routeur** :
```python
{
    "classification": "factual_question",
    "reasoning": "L'utilisateur demande...",
    "needs_retrieval": True
}
```

**Activation/Désactivation** dans `config` :
```python
use_query_router = True  # ou False
```

Si désactivé, toutes les requêtes déclenchent une récupération de documents.

---

## Condensation de requête

Reformule la question en tenant compte du contexte conversationnel.

**Exemple** :
```
Historique : "Quels sont les masters à l'EILCO ?"
Nouvelle requête : "Quels sont les prérequis ?"
Condensée : "Quels sont les prérequis pour les masters de l'EILCO ?"
```

Implémentation dans `RAG.py` :
```python
condensed_query = rag_system.condense_query_for_retriever(
    request.message,
    chat_history=hist
)
```

---

## Composants du système

### Initialisation au démarrage
```python
# Base de connaissances vectorielle
kb = Knowledge_base(...)

# Système RAG
rag_system = RAG(
    model_api_url=config.llm_api_url,
    model_name=config.llm_name,
    retriever=kb.retriever,
    prompt=config.prompt
)

# Routeur de requêtes (optionnel)
if config.use_query_router:
    query_router = QueryRouter(...)
```

### Vérification au démarrage
```python
@app.on_event("startup")
async def startup_event():
    init_db()
    if rag_system.retriever is None:
        raise RuntimeError("Knowledge base not loaded...")
```

L'API refuse de démarrer si la base de connaissances n'est pas chargée.

---

## Modifications courantes

### Changer le nombre de messages dans l'historique
```python
def get_history(session_id: str, limit: int = 6):  # Modifier limit
```

### Modifier la troncature de l'historique
```python
if role == "assistant" and len(content) > 50:  # Modifier 50
    content = content[:50] + "..."
```

### Changer le nombre de documents récupérés

Config est une classe, une instance est creée lors due lancement du api, ces attributs prennent des valeurs par des défauts, et peuvent être modifiées lors de l'initation 

Exemple pour changer le nombre des fichiers retournés :
```python
top_k = 5  # Ajuster selon le besoin
```
Pour désactiver le routeur

Dans `config.py` :
```python
use_query_router = False
```

---

## Logs

Les logs principaux affichés :
```python
print(f"Requête reçue pour la session {request.session_id} : {request.message}")
print(f"Historique de chat pour la session {request.session_id}:\n{chat_history}")
print(f"Query classification: {classification}")
print(f"Needs retrieval: {needs_retrieval}")
print(f"Requête condensée : {condensed_query}")
print(f"Récupéré {len(docs)} documents pertinents")
```

---

## Gestion d'erreurs

### Codes d'erreur

- **503** : Base de connaissances non chargée
- **500** : Erreur générale de traitement

### Réponse par défaut en cas d'erreur
```python
if 'choices' in response and len(response['choices']) > 0:
    answer = response['choices'][0]['message']['content']
else:
    answer = "Désolé, je n'ai pas pu générer une réponse."
```

---

## Format de réponse attendu du LLM
Le format ci-dessous est celui qui est envoyé par llama.cpp 
```json
{
    "choices": [
        {
            "message": {
                "content": "La réponse générée..."
            }
        }
    ]
}
```

## Modèles de données

### Chat (Requête)
```python
class Chat(BaseModel):
    session_id: str
    message: str
```
cela correspond a un dictionnaire json envoyé sous la forme:
```json
{
    "session_id":..,
    "message":"...."
}
```

### QueryResponse (Réponse)
```python
class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[dict]
```

cela correspond a un dictionnaire json qui est attendu sous la forme:
```json
{
    "query":"...",
    "answer":"....",
    "sources":[...]
}
---

## Démarrage du serveur

### Mode développement
```bash
python api.py
```

ou
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### Mode production
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --workers 4
```
