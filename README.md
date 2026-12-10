# PyBot : chatbot Python & génie logiciel

Chatbot en ligne de commande, écrit en **Python pur** (aucune dépendance).
Il répond à des questions sur Python et le génie logiciel (POO, tests, UML, Scrum, SOLID, Git...).

## Lancer

```bash
python main.py                 # ou : python -m chatbot
python main.py --threshold 0.3 # seuil de confiance personnalisé
python main.py --intents mon_fichier.json
```

Commandes dans le chat : `/topics`, `/help`, `/quit`.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Architecture

```
chatbot_project/
├── main.py                  # point d'entrée
├── chatbot/
│   ├── engine.py            # Intent, Prediction, ChatBot (logique métier)
│   ├── cli.py               # interface console (séparée du moteur)
│   ├── __main__.py          # python -m chatbot
│   └── data/intents.json    # base de connaissances (modifiable sans toucher au code)
└── tests/test_chatbot.py    # tests unitaires
└──app.py                    #application
```

Séparation des responsabilités : le moteur ne fait ni `print` ni `input`, il peut donc être
réutilisé avec une autre interface (web, Telegram...). Les connaissances sont dans un JSON.

## Fonctionnement du moteur

1. **Normalisation** : minuscules, suppression des accents, tokenisation, retrait des mots vides.
2. **Correction des fautes** : `difflib.get_close_matches` sur le vocabulaire connu.
3. **Vectorisation TF-IDF** de chaque pattern d'intent.
4. **Similarité cosinus** entre la question et chaque pattern ; le meilleur score décide.
5. Si le score est sous le **seuil**, réponse de repli + suggestions des sujets proches.

## Ajouter un sujet

Ajouter un objet dans `intents.json` :

```json
{
  "tag": "mon_sujet",
  "description": "Libellé affiché dans /topics",
  "patterns": ["exemple de question", "autre formulation"],
  "responses": ["Réponse du bot"]
}
```

Plus il y a de patterns variés, meilleure est la détection. Le test
`DefaultDataTests` valide automatiquement le fichier.

## Pistes d'amélioration

- Mémoire de contexte (questions de suivi).
- Interface web (Flask/FastAPI) ou bot Telegram en réutilisant `ChatBot`.
- Remplacer TF-IDF par un modèle de classification (scikit-learn) ou des embeddings.
