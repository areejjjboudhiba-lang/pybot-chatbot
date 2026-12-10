# PyBot : chatbot Python & génie logiciel

Chatbot capable de répondre à des questions sur Python et le génie logiciel (POO, tests, UML, Scrum, SOLID, Git...).
Le projet propose une **interface en ligne de commande** et une **interface web Streamlit**, avec un moteur Python sans dépendance externe.

## Lancer le chatbot

### Installation

```bash
python -m pip install -r requirements.txt
```

### Interface console

```bash
python main.py
# ou
python -m chatbot

python main.py --threshold 0.3
python main.py --intents mon_fichier.json
```

Commandes disponibles dans le chat : `/topics`, `/help`, `/quit`.

### Interface web Streamlit

```bash
streamlit run app.py
```

L’interface web conserve l’historique des messages pendant la session, affiche les sujets disponibles dans une barre latérale et permet de réinitialiser la conversation.

## Tests

```bash
python -m unittest discover -s tests -v
```

Les tests couvrent la normalisation du texte, la correction orthographique, la détection des intents, les réponses de repli, les commandes CLI et le chargement des données JSON.

## Architecture

```text
pybot-chatbot/
├── main.py                  # lanceur de l'interface console
├── app.py                   # interface web Streamlit
├── requirements.txt         # dépendances (Streamlit et pytest)
├── chatbot/
│   ├── engine.py            # Intent, Prediction, ChatBot (logique métier)
│   ├── cli.py               # interface console
│   ├── __init__.py          # exports du paquet
│   ├── __main__.py          # lanceur python -m chatbot
│   └── data/
│       └── intents.json     # base de connaissances
└── tests/
    └── test_chatbot.py      # tests unitaires
```

La séparation des responsabilités permet au moteur de rester indépendant des interfaces : `ChatBot` ne réalise aucun `print` ni `input` et peut être utilisé depuis la console ou Streamlit. Les connaissances sont stockées dans un fichier JSON modifiable sans toucher au code du moteur.

## Fonctionnement du moteur

1. **Normalisation** : minuscules, suppression des accents, tokenisation et retrait des mots vides.
2. **Correction des fautes** : `difflib.get_close_matches` compare les mots au vocabulaire connu.
3. **Indexation TF-IDF** : chaque pattern d’intent est transformé en vecteur pondéré.
4. **Similarité cosinus** : la question est comparée à chaque pattern.
5. **Seuil de confiance** : si aucun intent ne dépasse le seuil, une réponse de repli est proposée avec les sujets les plus proches.

Le moteur prend aussi en charge une graine aléatoire pour rendre les réponses reproductibles, ainsi qu’un historique des échanges et une méthode pour réinitialiser la conversation.

## Ajouter un sujet

Ajouter un objet dans `chatbot/data/intents.json` :

```json
{
  "tag": "mon_sujet",
  "description": "Libellé affiché dans /topics",
  "patterns": ["exemple de question", "autre formulation"],
  "responses": ["Réponse du bot"]
}
```

Plus il y a de patterns variés, meilleure est la détection. Le test `DefaultDataTests` valide automatiquement le fichier.

## Pistes d'amélioration

- Mémoire de contexte pour les questions de suivi.
- Déploiement sur une plateforme compatible Streamlit.
- Remplacer TF-IDF par un modèle de classification (scikit-learn) ou des embeddings.
