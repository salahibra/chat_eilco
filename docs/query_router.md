# Documentation query_router.py - Guide Complet

## Vue d'ensemble

Le fichier `query_router.py` implémente un **routeur de requêtes intelligent** basé sur LangGraph. Il classe les requêtes utilisateur pour déterminer si une récupération documentaire est nécessaire, optimisant ainsi les ressources et la qualité des réponses.

---

## Architecture

### Technologie : LangGraph

Utilise **LangGraph** (framework de flux de travail) pour orchestrer le pipeline de classification :

```python
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
```

**Avantages LangGraph**
- Pipeline stateful structuré
- Nœuds et arêtes explicites
- Traçabilité du flux
- Facilement extensible

---

## État du workflow

### QueryRouterState : TypedDict

Définit l'état partagé du workflow LangGraph.

```python
class QueryRouterState(TypedDict):
    """State for the query router workflow"""
    query: str
    chat_history: str
    classification: Literal["conversational", "knowledge_seeking", "ambiguous"]
    reasoning: str
    needs_retrieval: bool
```

#### Champs

| Champ | Type | Description |
|-------|------|-------------|
| `query` | str | Requête utilisateur à classifier |
| `chat_history` | str | Historique conversationnel pour contexte |
| `classification` | Literal | Type de requête : "conversational", "knowledge_seeking", ou "ambiguous" |
| `reasoning` | str | Explication de la classification |
| `needs_retrieval` | bool | Doit-on récupérer des documents ? |

#### Exemple d'état

```python
state = QueryRouterState(
    query="Quels sont les masters à l'EILCO ?",
    chat_history="Historique...",
    classification="knowledge_seeking",
    reasoning="Requête factuelle, contient question word 'quels'",
    needs_retrieval=True
)
```

---

## Classe QueryRouter

Classe principale orchestrant la classification des requêtes.

### Initialisation

```python
class QueryRouter:
    def __init__(self, llm_api_url: str, llm_name: str):
        self.llm_api_url = llm_api_url
        self.llm_name = llm_name
        self.graph = self._build_graph()
```

#### Paramètres

| Paramètre | Type | Description |
|-----------|------|-------------|
| `llm_api_url` | str | URL de l'API LLM (ex: llama.cpp) |
| `llm_name` | str | Nom du modèle (ex: "mistral") |

#### Attributs

```python
self.llm_api_url = llm_api_url        # URL LLM
self.llm_name = llm_name              # Nom modèle
self.graph = ...                      # Workflow LangGraph compilé
```

#### Exemple

```python
from query_router import QueryRouter

router = QueryRouter(
    llm_api_url="http://localhost:8080/v1/chat/completions",
    llm_name="mistral"
)
```

---

## Architecture du Workflow

### Construction du graphe

```python
def _build_graph(self):
    """Build the LangGraph workflow"""
    graph = StateGraph(QueryRouterState)
    
    # Add nodes
    graph.add_node("classify", self._classify_query)
    graph.add_node("route", self._route_query)
    
    # Add edges
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "route")
    graph.add_edge("route", END)
    
    return graph.compile()
```

### Structure du flux

```
START
  ↓
[classify] ← Nœud 1 : Classifier la requête
  ↓
[route] ← Nœud 2 : Router la requête
  ↓
END
```

---

## Méthodes principales

### 1. `_call_llm(messages: list, max_tokens: int = 256) -> str`

Appelle l'API LLM (llama.cpp) pour obtenir des réponses.

#### Signature
```python
def _call_llm(self, messages: list, max_tokens: int = 256) -> str:
    """Call the LLM API and return the response content"""
```

#### Paramètres

| Paramètre | Type | Défaut | Description |
|-----------|------|--------|-------------|
| `messages` | list | - | Messages au format OpenAI |
| `max_tokens` | int | 256 | Limite de réponse |

#### Format des messages
```python
messages = [
    {"role": "system", "content": "Tu es un expert..."},
    {"role": "user", "content": "Question ici"}
]
```

#### Payload LLM
```json
{
    "model": "mistral",
    "messages": [...],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": false
}
```

#### Retour
```python
str : Contenu de la réponse du LLM
     Ou "unknown" en cas d'erreur
```

#### Gestion d'erreurs
```python
try:
    response = requests.post(...)
    result = response.json()
    if 'choices' in result and len(result['choices']) > 0:
        return result['choices'][0]['message']['content']
    else:
        return "unknown"
except Exception as e:
    print(f"Error calling LLM: {str(e)}")
    return "unknown"
```

#### Exemple
```python
response = router._call_llm([
    {"role": "system", "content": "Tu es un expert..."},
    {"role": "user", "content": "Classifie cette requête"}
])
print(response)  # JSON string
```

---

### 2. `_parse_json_response(response: str) -> dict`

Parse la réponse JSON du LLM, gérant différents formats de réponse.

#### Signature
```python
def _parse_json_response(self, response: str) -> dict:
    """Parse JSON from LLM response, handling various formats.
    Extracts JSON even if wrapped in markdown code blocks."""
```

#### Paramètres
- `response` (str) : Réponse brute du LLM

#### Stratégies de parsing (ordre)

**Stratégie 1 : Parse direct**
```python
try:
    return json.loads(response)
except json.JSONDecodeError:
    pass
```

**Stratégie 2 : Extraire du bloc markdown**
```python
json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response, re.DOTALL)
# Exemple:
# ```json
# {"classification": "knowledge_seeking"}
# ```
```

**Stratégie 3 : Extraire objet JSON brut**
```python
json_match = re.search(r'\{.*\}', response, re.DOTALL)
```

**Stratégie 4 : Fallback**
```python
return {
    "classification": "ambiguous",
    "reasoning": "Failed to parse LLM response"
}
```

#### Retour
```python
dict : Objet JSON parsé
{
    "classification": "knowledge_seeking",
    "reasoning": "..."
}
```

#### Exemples de réponses gérées

```python
# Format 1 : JSON pur
'{"classification": "knowledge_seeking", "reasoning": "..."}'
# ✅ Parsé par stratégie 1

# Format 2 : JSON dans markdown
'```json\n{"classification": "knowledge_seeking"}\n```'
# ✅ Parsé par stratégie 2

# Format 3 : JSON embé dans texte
'Voici la classification: {"classification": "knowledge_seeking"}'
# ✅ Parsé par stratégie 3

# Format 4 : Réponse cassée
'Réponse invalide'
# ✅ Fallback à ambiguous
```

---

### 3. `_classify_query(state: QueryRouterState) -> QueryRouterState`

**Nœud LangGraph 1** : Classifie l'intention de la requête en utilisant le LLM.

#### Signature
```python
def _classify_query(self, state: QueryRouterState) -> QueryRouterState:
    """Node: Classify the query intent using LLM
    Returns: conversational, knowledge_seeking, or ambiguous"""
```

#### Paramètres
- `state` (QueryRouterState) : État du workflow

#### Processus

1. **Extraction contexte**
   ```python
   query = state["query"]
   chat_history = state.get("chat_history", "")
   ```

2. **Génération prompt personnalisé**
   ```python
   classification_prompt = get_query_router_prompt(query, chat_history)
   # Prompt provient de eilco_prompts.py
   ```

3. **Appel LLM**
   ```python
   response = self._call_llm([
       {"role": "system", "content": "Tu es un expert..."},
       {"role": "user", "content": classification_prompt}
   ])
   ```

4. **Parse réponse**
   ```python
   result = self._parse_json_response(response)
   classification = result.get("classification", "ambiguous")
   reasoning = result.get("reasoning", "")
   ```

5. **Validation**
   ```python
   if classification not in ["conversational", "knowledge_seeking", "ambiguous"]:
       classification = "ambiguous"
   ```

6. **Mise à jour état**
   ```python
   state["classification"] = classification
   state["reasoning"] = reasoning
   return state
   ```

#### Classifications possibles

| Classification | Description | Exemple |
|---|---|---|
| `conversational` | Réponse social, pas besoin de documents | "Bonjour!", "Merci", "Au revoir" |
| `knowledge_seeking` | Question factuelle, besoin de récupération | "Quels sont les masters ?", "Explique..." |
| `ambiguous` | Intention incertaine | Réponse LLM cassée |

#### Logs
```python
print(f"Router LLM response: {response}")
# Affiche la réponse brute du LLM
```

---

### 4. `_route_query(state: QueryRouterState) -> QueryRouterState`

**Nœud LangGraph 2** : Détermine si une récupération documentaire est nécessaire.

#### Signature
```python
def _route_query(self, state: QueryRouterState) -> QueryRouterState:
    """Node: Determine if retrieval is needed based on classification.
    Always checks for questions, even if LLM classified as conversational."""
```

#### Logique hybride (LLM + règles)

Combine classification LLM avec détection de patterns pour plus de robustesse.

#### Étape 1 : Patterns purement conversationnels

```python
conversational_only_patterns = [
    "svp", "s'il vous plaît", "s'il te plaît", "stp",
    "merci", "thank you", "gracias",
    "d'accord", "ok", "oui", "non", "yes", "no",
    "super", "cool", "good", "bien",
    "à bientôt", "au revoir", "goodbye", "bye",
    "bonjour", "hello", "salut", "hi", "coucou",
    "pardon", "sorry", "excuse"
]

is_pure_conversational = query_lower in conversational_only_patterns
```

**Si match exact** :
```python
if is_pure_conversational:
    state["needs_retrieval"] = False
    state["reasoning"] = "Pure conversational pattern..."
    return state
```

**Exemples**
```python
"merci" → needs_retrieval=False
"oui" → needs_retrieval=False
"bonjour" → needs_retrieval=False
```

#### Étape 2 : Détection de mots interrogatifs français

```python
french_question_words = [
    "quoi", "quand", "où", "pourquoi", "comment", "quels", "quelle", "quel",
    "qui", "que", "qu'", "lequel", "laquelle", "lesquels", "lesquelles",
    "à quoi", "à qui", "de quoi", "de qui", "combien"
]
```

**Matching**
```python
has_question_word = False
for word in french_question_words + english_question_words:
    if (query_lower.startswith(word) or 
        f" {word}" in query_lower or 
        f" {word} " in f" {query_lower} "):
        has_question_word = True
        break
```

**Exemples**
```python
"Quels sont les masters ?" → has_question_word=True
"Donne-moi les masters" → has_question_word=False
"Où est l'école ?" → has_question_word=True
```

#### Étape 3 : Détection de mots interrogatifs anglais

```python
english_question_words = [
    "what", "when", "where", "why", "how", "which", "who", "whom", "whose"
]
```

#### Étape 4 : Détection de point d'interrogation

```python
has_question_mark = "?" in query
```

#### Étape 5 : Détection d'indicateurs de demande

```python
request_indicators = [
    "explique", "explain", "donne", "give", "dis", "tell", "montre", "show",
    "listes", "list", "énumère", "enumerate", "décris", "describe",
    "donne-moi", "dites-moi", "telle-moi"
]

has_request = any(indicator in query_lower for indicator in request_indicators)
```

**Exemples**
```python
"Explique les masters" → has_request=True
"Montre-moi les formations" → has_request=True
"Énumère les masters" → has_request=True
```

#### Étape 6 : Override classification

```python
if has_question_mark or has_question_word or has_request:
    classification = "knowledge_seeking"
    state["reasoning"] = f"Override: question détectée..."
```

**Important** : Les patterns de questions **override** la classification LLM conversational.

**Exemples d'override**
```python
# LLM dit conversational, mais détecte question
LLM: "conversational"
Pattern: "?" trouvé
→ Override : "knowledge_seeking"

# LLM dit conversational, mais "quels" détecté
LLM: "conversational"
Pattern: "quels" au début
→ Override : "knowledge_seeking"
```

#### Étape 7 : Détermination needs_retrieval

```python
if classification == "conversational":
    needs_retrieval = False
elif classification == "knowledge_seeking":
    needs_retrieval = True
else:  # ambiguous
    needs_retrieval = False  # Safe default
```

#### Mise à jour état

```python
state["needs_retrieval"] = needs_retrieval
return state
```

#### Logs debug

```python
print(f"DEBUG: Query='{query_lower}'")
print(f"DEBUG: has_question_mark={has_question_mark}, has_question_word={has_question_word}, has_request={has_request}")
```

---

### 5. `route(query: str, chat_history: str = "") -> dict`

**Méthode publique** : Point d'entrée principal pour router une requête.

#### Signature
```python
def route(self, query: str, chat_history: str = "") -> dict:
    """Main entry point: Route a query and determine if retrieval is needed.
    
    Args:
        query: The user query
        chat_history: Optional chat history context
        
    Returns:
        dict with keys:
        - needs_retrieval: bool
        - classification: str
        - reasoning: str"""
```

#### Paramètres

| Paramètre | Type | Défaut | Description |
|-----------|------|--------|-------------|
| `query` | str | - | Requête utilisateur |
| `chat_history` | str | "" | Historique conversationnel |

#### Retour
```python
dict : Résultat du routing
{
    "needs_retrieval": bool,         # Faut-il récupérer ?
    "classification": str,            # Type de requête
    "reasoning": str                  # Explication
}
```

#### Flux interne

1. **Initialiser état**
   ```python
   initial_state = QueryRouterState(
       query=query,
       chat_history=chat_history,
       classification="ambiguous",
       reasoning="",
       needs_retrieval=False
   )
   ```

2. **Exécuter workflow**
   ```python
   result = self.graph.invoke(initial_state)
   # → _classify_query → _route_query
   ```

3. **Retourner résultat**
   ```python
   return {
       "needs_retrieval": result["needs_retrieval"],
       "classification": result["classification"],
       "reasoning": result["reasoning"]
   }
   ```

#### Exemples

**Exemple 1 : Requête factuelle**
```python
result = router.route("Quels sont les masters ?")
# Résultat:
# {
#     "needs_retrieval": True,
#     "classification": "knowledge_seeking",
#     "reasoning": "Question détectée avec '?'"
# }
```

**Exemple 2 : Réponse conversationnelle**
```python
result = router.route("Merci !")
# Résultat:
# {
#     "needs_retrieval": False,
#     "classification": "conversational",
#     "reasoning": "Pure conversational pattern: 'merci'"
# }
```

**Exemple 3 : Demande d'information**
```python
result = router.route("Explique les prérequis des masters")
# Résultat:
# {
#     "needs_retrieval": True,
#     "classification": "knowledge_seeking",
#     "reasoning": "Override: question détectée (request=True)"
# }
```

**Exemple 4 : Requête ambiguë**
```python
result = router.route("Lorem ipsum dolor sit amet")
# Résultat:
# {
#     "needs_retrieval": False,
#     "classification": "ambiguous",
#     "reasoning": "Pas de patterns détectés"
# }
```

---

## Intégration avec api.py

### Initialisation au démarrage

```python
# Dans api.py
config = Config()

if config.use_query_router:
    query_router = QueryRouter(
        llm_api_url=config.llm_api_url,
        llm_name=config.llm_name
    )
else:
    query_router = None
```

### Utilisation dans endpoint `/chat`

```python
@app.post("/chat")
async def chat(request: Chat):
    hist = get_history(request.session_id)
    
    # Router activé
    if query_router:
        routing_result = query_router.route(
            request.message,
            chat_history="\n".join([f"{m['role']}: {m['content']}" for m in hist])
        )
        classification = routing_result["classification"]
        reasoning = routing_result["reasoning"]
        needs_retrieval = routing_result["needs_retrieval"]
        
        print(f"Query classification: {classification}")
        print(f"Needs retrieval: {needs_retrieval}")
    else:
        needs_retrieval = True
    
    # Récupération conditionnelle
    if needs_retrieval:
        docs = rag_system.retriever.invoke(condensed_query)
    else:
        docs = []
```

---

## Prompts personnalisés EILCO

### Intégration avec eilco_prompts

```python
from eilco_prompts import get_query_router_prompt

classification_prompt = get_query_router_prompt(query, chat_history)
```

Le prompt est généré dynamiquement selon :
- La requête utilisateur
- L'historique conversationnel
- Contexte EILCO personnalisé

---

## Cas d'usage

### Cas 1 : Question factuelle

```python
query = "Quels sont les prérequis pour le master IA ?"

result = router.route(query)
# needs_retrieval=True (contient "?" et "quels")
# classification="knowledge_seeking"
```

**Flux complet**
```
1. _classify_query() → LLM classifie
2. _route_query() :
   - has_question_mark=True (?)
   - has_question_word=True (quels)
   - has_request=False
   - Override : knowledge_seeking
   → needs_retrieval=True
```

### Cas 2 : Demande d'explication

```python
query = "Explique le programme du master"

result = router.route(query)
# needs_retrieval=True (contient "explique")
# classification="knowledge_seeking"
```

### Cas 3 : Politesse pure

```python
query = "Merci beaucoup"

result = router.route(query)
# needs_retrieval=False (pure conversational)
# classification="conversational"
```

### Cas 4 : Suivi contextuel

```python
chat_history = """
user: Quels sont les masters ?
assistant: Les masters de l'EILCO sont...
"""
query = "Et pour Génie Logiciel ?"

result = router.route(query, chat_history=chat_history)
# needs_retrieval=True (contexte historique aidé)
# classification="knowledge_seeking"
```

### Cas 5 : Requête ambiguë

```python
query = "Blah blah blah"

result = router.route(query)
# needs_retrieval=False (aucun pattern détecté)
# classification="ambiguous"
```

---

## Configuration

### Activation/Désactivation

**Dans config.py**
```python
# Activer le router
self.use_query_router = True

# Désactiver le router (toutes requêtes → retrieval)
self.use_query_router = False
```

### Paramètres LLM utilisés

```python
router = QueryRouter(
    llm_api_url="http://localhost:8080/v1/chat/completions",
    llm_name="mistral"
)
```

**Payload interne**
```json
{
    "model": "mistral",
    "messages": [...],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": false
}
```

---

## Dépendances

```python
import json
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict, Annotated
import requests
from eilco_prompts import get_query_router_prompt
```

### Packages requis
- `langgraph` : Workflow orchestration
- `typing-extensions` : TypedDict support
- `requests` : Appels HTTP
- `eilco_prompts` : Prompts personnalisés

---

## Flux complet de classification

```
route(query, chat_history)
    ↓
1. Initialiser état
    ├─ query
    ├─ chat_history
    ├─ classification="ambiguous"
    ├─ reasoning=""
    └─ needs_retrieval=False
    ↓
2. Exécuter workflow LangGraph
    ├─ START
    ├─ _classify_query()
    │   ├─ Générer prompt EILCO
    │   ├─ Appel LLM (température=0.0)
    │   ├─ Parser JSON réponse
    │   └─ Mettre à jour classification
    │
    ├─ _route_query()
    │   ├─ Vérifier patterns purs conversationnels
    │   ├─ Détecter points d'interrogation
    │   ├─ Détecter mots interrogatifs (FR/EN)
    │   ├─ Détecter indicateurs de demande
    │   ├─ Override classification si question
    │   └─ Définir needs_retrieval
    │
    └─ END
    ↓
3. Retourner résultat
    {
        "needs_retrieval": bool,
        "classification": str,
        "reasoning": str
    }
```

---

## Performance

### Temps de classification

- **LLM call** : 100-500 ms
- **Pattern detection** : < 5 ms
- **Total** : ~100-500 ms par requête

### Optimisation

Pour réduire latence :
```python
# Option 1 : Désactiver router (le plus rapide)
use_query_router = False

# Option 2 : Utiliser modèle LLM plus rapide
llm_name = "orca-mini"  # Plus petit que mistral
```

---

## Logs et débogage

### Logs produits

```python
print(f"Router LLM response: {response}")
# Affiche réponse brute du LLM

print(f"DEBUG: Query='{query_lower}'")
print(f"DEBUG: has_question_mark={has_question_mark}, has_question_word={has_question_word}, has_request={has_request}")
# Affiche détails pattern matching
```

### Exemple de logs

```
Router LLM response: {"classification": "knowledge_seeking", "reasoning": "Requête factuelle sur les masters"}
DEBUG: Query='quels sont les masters ?'
DEBUG: has_question_mark=True, has_question_word=True, has_request=False
```

---

## Patterns détectés

### Patterns conversationnels (pas de retrieval)

```
Politesse: svp, s'il vous plaît, merci, au revoir, bonjour
Affirmations: oui, non, ok, d'accord, bien, super
Émotion: cool, c'est aimable, c'est gentil
```

### Patterns de questions (retrieval)

```
Français: quoi, quand, où, pourquoi, comment, quels, quel, qui, que, lequel
Anglais: what, when, where, why, how, which, who, whom, whose
Symbole: ? (point d'interrogation)
```

### Patterns de demande (retrieval)

```
Français: explique, donne, dis, montre, listes, énumère, décris, détailles
Anglais: explain, give, tell, show, list, enumerate, describe, detail
Formes: donne-moi, dites-moi, telle-moi
```

---

## Exemples complets

### Exemple 1 : Setup et utilisation basique

```python
from query_router import QueryRouter

# Initialisation
router = QueryRouter(
    llm_api_url="http://localhost:8080/v1/chat/completions",
    llm_name="mistral"
)

# Requête
result = router.route("Quels sont les masters ?")
print(result)
# {
#     "needs_retrieval": True,
#     "classification": "knowledge_seeking",
#     "reasoning": "Override: question détectée (? =True, word=True, request=False)"
# }
```

### Exemple 2 : Avec historique

```python
chat_history = """user: Quels sont les formations disponibles ?
assistant: L'EILCO propose plusieurs formations..."""

result = router.route(
    "Et les prérequis ?",
    chat_history=chat_history
)
# needs_retrieval=True (question relative au contexte)
```

### Exemple 3 : Intégration avec api.py

```python
from config import Config
from query_router import QueryRouter

config = Config()
router = QueryRouter(
    llm_api_url=config.llm_api_url,
    llm_name=config.llm_name
)

# Utilisation
message = "Quels masters ?"
routing = router.route(message)

if routing["needs_retrieval"]:
    print("→ Récupérer documents")
else:
    print("→ Pas de récupération")
```

### Exemple 4 : Gestion d'erreurs

```python
try:
    result = router.route("Question")
    if result["needs_retrieval"]:
        # Récupérer docs
        pass
except Exception as e:
    print(f"Router error: {e}")
    # Fallback : toujours récupérer
    needs_retrieval = True
```

---

