# Documentation Technique Frontend

Ce document détaille l'architecture, la structure des fichiers et le fonctionnement du frontend de l'application de ChatEILCO. L'application est construite avec **React** et suit une architecture séparant la logique métier, la couche de service et l'interface utilisateur.

## 1. Vue d'ensemble de l'Architecture

L'application suit le principe de **Séparation des Préoccupations (SoC)** :

* **UI Components (`/components`)** : Composants présentationnels qui reçoivent des données via props.
* **Business Logic (`/hooks`)** : Gestion de l'état complexe et des effets de bord via des Custom Hooks.
* **Data Layer (`/services`)** : Communication avec l'API backend et normalisation des données.

## 2. Arborescence du Projet

```text
src
│
├── App.jsx             # Composant racine (Layout principal)
├── main.jsx            # Point d'entrée React (Montage DOM)
│
├── components/         # Composants d'interface utilisateur
│   ├── ChatContainer.jsx   # Zone principale (contient MessageList + ChatInput)
│   ├── MessageList.jsx     # Liste défilante des messages
│   ├── Message.jsx         # Bulle de message (rendu Markdown + Sources)
│   ├── ChatInput.jsx       # Zone de saisie utilisateur
│   ├── Sidebar.jsx         # Historique des conversations
│   └── Navbar.jsx          # Barre supérieure
│
├── hooks/              # Logique métier réutilisable
│   └── useChat.js          # Hook principal (État des chats, Envoi, Sessions)
│
├── services/           # Communication API
│   └── chatApi.js          # Appels Fetch et parsing des réponses
│
└── *.css               # Feuilles de styles (Modulaires ou globales)

```

## 3. Composants Clés

### `App.jsx`

Il initialise le hook `useChat` et distribue les fonctions et l'état aux composants enfants (`Sidebar`, `ChatContainer`).

### `Message.jsx`

Gère l'affichage d'un message individuel.

* **Rendu Markdown** : Utilise `react-markdown` et `remark-gfm` pour formater les réponses du bot.
* **Citations/Sources** : Affiche les références `[1]` interactives. Au survol (hover), une infobulle (Tooltip) affiche le nom du fichier et l'extrait de contenu. La position du tooltip est calculée dynamiquement pour éviter de sortir de l'écran.
* **Copie** : Bouton pour copier le texte dans le presse-papier.

### `Sidebar.jsx`

Affiche l'historique des conversations stockées localement. Permet de :

* Créer une nouvelle conversation (`New Chat`).
* Sélectionner une conversation existante.
* Supprimer une conversation.

## 4. Gestion de l'État (Hooks)

### `useChat.js`

Ce custom hook centralise toute la logique de l'application.

**États gérés :**

* `conversations` : Tableau de toutes les conversations.
* `currentConversationId` : ID de la conversation active.
* `sessionId` : Identifiant unique de session pour le backend.
* `isLoading` : État de chargement pendant l'appel API.

**Fonctions exposées :**

* `sendMessage(text)` : Gère l'ajout optimiste du message utilisateur, l'appel API, et la mise à jour avec la réponse du bot.
* `createNewChat()` : Initialise une conversation vide.
* `deleteConversation(id)` : Supprime une entrée de l'historique.

## 5. Couche Service (API)

### `services/chatApi.js`

Isole la complexité des requêtes HTTP.

* **Endpoint** : `POST /api/chat`
* **Responsabilités** :
1. Envoi des données (JSON stringify).
2. Gestion des erreurs HTTP (4xx, 5xx).


## 6. Dépendances Principales

* **React** : Bibliothèque UI.
* **Lucide-React** : Icônes (Sidebar, Boutons copier, etc.).
* **React-Markdown** : Rendu du texte riche provenant du LLM.
* **Remark-Gfm** : Support des tables, listes et extensions GitHub pour le Markdown.