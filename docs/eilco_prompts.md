# Documentation prompts.py - Système de Prompts ChatEILCO

## Vue d'ensemble

Le fichier `eilco_prompts.py` centralise tous les prompts, personas et configurations liées au comportement du système RAG de ChatEILCO. Il permet une personnalisation facile du ton, du style et des réponses de l'assistant selon différents rôles.

---

# Structure du fichier

### Informations sur l'établissement
```python
SCHOOL_INFO = {
    "name": "EILCO",
    "full_name": "École d'Ingénieur du Littoral Côte d'Opale",
    "cities": ["Calais", "Dunkerque", "Saint-Omer", "Longuenesse"],
    "region": "Hauts-de-France",
    "type": "École d'Ingénieur",
    "language": "French"
}
```

Informations de base sur l'établissement, utilisables pour contextualiser les réponses.

---

## Personas disponibles

Le fichier définit 4 personas différents pour adapter le comportement de l'assistant :

### 1. Academic Advisor (Conseiller Académique)

**Spécialisation** : Cursus, formations, parcours académiques

**Ton** : Professionnel, bienveillant, informatif

**Domaines d'expertise** :
- Cursus et spécialisations
- Prérequis académiques
- Débouchés professionnels

### 2. Student Support (Assistant Étudiant)

**Spécialisation** : Questions administratives et vie étudiante

**Ton** : Accessible, amical, utile

**Domaines d'expertise** :
- Administration
- Vie étudiante
- Services et activités
- Logement et aides

### 3. Career Advisor (Conseiller Carrière)

**Spécialisation** : Orientation professionnelle

**Ton** : Motivant, professionnel, orienté solutions

**Domaines d'expertise** :
- Métiers et débouchés
- Alternance et stages
- Entreprises partenaires
- Insertion professionnelle

### 4. Technical Support (Support Technique)

**Spécialisation** : Questions techniques et informatiques

**Ton** : Clair, précis, technique

**Domaines d'expertise** :
- Infrastructure IT
- Plateformes numériques
- Ressources techniques

---

## Prompts système

### Prompt par défaut

Utilisé lorsqu'aucun rôle spécifique n'est défini.

**Caractéristiques** :
- Présentation comme assistant virtuel officiel de l'EILCO
- Liste des domaines couverts (formations, vie étudiante, débouchés, administration)
- Instructions de répondre en français avec professionnalisme
- Consigne de se baser UNIQUEMENT sur les documents fournis

### Prompts spécifiques par rôle

Chaque persona dispose d'un prompt système personnalisé qui :
- Définit son identité et son rôle
- Liste ses domaines de spécialisation
- Précise le ton à adopter
- Inclut des instructions spécifiques au rôle

**Exemple pour le rôle académique** :
```python
SYSTEM_PROMPTS["academic"] = """Tu es {name}, l'assistant académique de l'EILCO.

Tu es spécialisé dans:
- Les cursus et formations proposés par l'EILCO
- Les parcours d'études et options disponibles
...
"""
```

---

## Prompts pour le routeur de requêtes

### Classification des intentions

Le prompt de classification analyse la requête utilisateur et la catégorise en 3 types :

**1. conversational**
- Salutations simples ("Bonjour", "Merci", "Au revoir")
- Petite discussion sans demande d'information
- UNIQUEMENT si aucune question n'est posée

**2. knowledge_seeking**
- Questions sur l'EILCO, formations, services, etc.
- Même si précédée d'une salutation ("Bonjour, quels sont les cursus ?")
- Toute requête avec mot interrogatif ou point d'interrogation
- Demandes d'informations, explications, règlements

**3. ambiguous**
- Intention peu claire (rare)

### Règles importantes

Le prompt inclut des règles explicites :
```
IMPORTANT:
- "Bonjour" SEUL = conversational
- "Bonjour, [question]" = knowledge_seeking (la question prime!)
- Une requête est "knowledge_seeking" si elle:
  * Commence par un mot interrogatif
  * Contient un point d'interrogation ?
  * Demande des informations, des explications ou des détails
```

### Format de sortie

Le routeur retourne un JSON structuré :
```json
{
    "classification": "knowledge_seeking",
    "reasoning": "La requête contient une question sur les cursus"
}
```

---

## Prompts pour la condensation de requêtes

### Objectif

Reformuler les questions des utilisateurs pour les rendre autonomes et claires, en intégrant le contexte conversationnel.

### Template
```python
QUERY_CONDENSE_PROMPTS["default"] = """Tu es un assistant qui reformule les questions...

Historique:
{chat_history}

Nouvelle question: {query}

Reformule cette question en une question autonome et claire en français.
Preserve le contexte important de l'historique."""
```

### Exemple d'utilisation

**Historique** :
```
user: Quels sont les masters à l'EILCO ?
assistant: L'EILCO propose plusieurs masters...
```

**Nouvelle question** : "Quels sont les prérequis ?"

**Question condensée** : "Quels sont les prérequis pour les masters de l'EILCO ?"

---

## Prompt RAG (Augmentation avec contexte)

Template principal pour la génération de réponses avec contexte documentaire :
```python
RAG_PROMPT = """Contexte institutionnel de l'EILCO:
---------------------
{context}
---------------------

En te basant UNIQUEMENT sur le contexte ci-dessus, réponds à la question de l'étudiant.

Question: {question}

Réponse:"""
```

**Variables** :
- `{context}` : Documents récupérés par le retriever
- `{question}` : Question de l'utilisateur

---

## Messages personnalisés

### Messages d'erreur et de feedback
```python
CUSTOM_MESSAGES = {
    "no_context_found": "Je n'ai pas trouvé d'information...",
    "kb_not_loaded": "La base de connaissances n'est pas disponible...",
    "error_response": "Désolé, une erreur s'est produite...",
    "welcome": "Bienvenue sur ChatEILCO! 👋 Je suis ici pour..."
}
```

**Utilisation** :
- Réponses cohérentes en cas d'absence de contexte
- Messages d'erreur conviviaux
- Message de bienvenue personnalisé


## Fonctions utilitaires

### `get_system_prompt(role: str = "default") -> str`

Récupère le prompt système pour un rôle donné.

**Paramètres** :
- `role` : "default", "academic", "student_support", "career", ou "technical_support"

**Retour** : Prompt système formaté avec les variables du persona

**Exemple** :
```python
prompt = get_system_prompt("academic")
# Retourne le prompt pour le conseiller académique
```

---

### `get_query_router_prompt(query: str, chat_history: str = "") -> str`

Génère le prompt pour le routeur de requêtes.

**Paramètres** :
- `query` : Question de l'utilisateur
- `chat_history` : Historique conversationnel (optionnel)

**Retour** : Prompt formaté avec la requête et l'historique

**Exemple** :
```python
prompt = get_query_router_prompt(
    "Quels sont les cursus ?",
    "user: Bonjour\nassistant: Bonjour!"
)
```

---

### `get_condense_prompt(query: str, chat_history: str = "") -> str`

Génère le prompt pour la condensation de requête.

**Paramètres** :
- `query` : Question actuelle
- `chat_history` : Historique conversationnel

**Retour** : Prompt formaté pour la reformulation

**Exemple** :
```python
prompt = get_condense_prompt(
    "Et les prérequis ?",
    "user: Quels masters proposez-vous ?\nassistant: Nous proposons..."
)
```

---

### `get_rag_prompt() -> str`

Retourne le template du prompt RAG.

**Retour** : Template avec placeholders `{context}` et `{question}`

**Exemple** :
```python
template = get_rag_prompt()
# Utilisé ensuite avec .format(context="...", question="...")
```

---

## Points d'attention

### Variables dans les prompts

Les prompts utilisent des placeholders :
- `{context}`, `{question}` : Pour le RAG
- `{query}`, `{chat_history}` : Pour le routeur et la condensation
- `{name}`, `{description}` : Pour les personas

**Important** : Ne pas oublier de formater ces variables lors de l'utilisation.

### Format JSON du routeur

Le routeur doit retourner un JSON valide :
```json
{"classification": "...", "reasoning": "..."}
```

Toute modification du prompt doit maintenir ce format.

### Langue

Tous les prompts sont en français pour :
- Cohérence avec le public cible (étudiants francophones)
- Meilleure qualité des réponses en français
- Respect du contexte institutionnel