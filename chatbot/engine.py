"""Moteur de PyBot : détection d'intention par similarité TF-IDF (python pur).

Principe :
    1. Le texte est normalisé (minuscules, sans accents) puis découpé en tokens ;
       les mots vides (stopwords) sont retirés.
    2. Chaque pattern d'intent est transformé en vecteur TF-IDF.
    3. La question de l'utilisateur est comparée à chaque pattern par similarité
       cosinus ; l'intent du meilleur pattern gagne s'il dépasse le seuil.
    4. Les fautes de frappe sont corrigées via difflib avant la comparaison.

Aucune dépendance externe n'est nécessaire.
"""

from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
from typing import Iterable, Optional

DEFAULT_INTENTS_PATH = Path(__file__).parent / "data" / "intents.json"

DEFAULT_FALLBACK = (
    "Je n'ai pas compris. Essaie de reformuler ou tape /topics pour voir mes sujets.",
)
EMPTY_INPUT_REPLY = "Je t'écoute... pose-moi une question sur Python ou le génie logiciel !"

# Score minimal pour proposer des suggestions quand aucun intent n'atteint le seuil.
SUGGESTION_MIN_SCORE = 0.15
# Longueur minimale d'un mot pour tenter une correction orthographique.
TYPO_MIN_LENGTH = 4

STOPWORDS = frozenset(
    """
    a an the is are was what how do does did i to in of and or with me my you your it
    for on at as be can could would should please about tell explain show give want
    need use using s t d l j n
    est es le la les un une des de du et ou que qu qui quoi quel quelle comment c ce
    cest en pour sur dans au aux je tu moi toi ton ta tes mon ma peux peut veux dis
    donne explique
    """.split()
)


def normalize(text: str) -> str:
    """Met en minuscules et retire les accents."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def tokenize(text: str) -> list[str]:
    """Découpe en tokens sans mots vides.

    Si la phrase ne contient que des mots vides (ex. « qui es tu »), on garde
    tous les tokens pour ne pas perdre l'information.
    """
    tokens = re.findall(r"[a-z0-9_]+", normalize(text))
    kept = [tok for tok in tokens if tok not in STOPWORDS]
    return [_stem(tok) for tok in (kept or tokens)]


def _stem(token: str) -> str:
    """Stemming minimal : retire le « s » du pluriel (tests -> test)."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


@dataclass(frozen=True)
class Intent:
    """Une intention : des façons de la formuler et des réponses possibles."""

    tag: str
    patterns: tuple[str, ...]
    responses: tuple[str, ...]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.tag:
            raise ValueError("Un intent doit avoir un 'tag' non vide.")
        if not self.patterns:
            raise ValueError(f"L'intent '{self.tag}' n'a aucun pattern.")
        if not self.responses:
            raise ValueError(f"L'intent '{self.tag}' n'a aucune réponse.")

    @classmethod
    def from_dict(cls, data: dict) -> "Intent":
        try:
            return cls(
                tag=data["tag"],
                patterns=tuple(data["patterns"]),
                responses=tuple(data["responses"]),
                description=data.get("description", ""),
            )
        except KeyError as exc:
            raise ValueError(f"Intent invalide, champ manquant : {exc}") from exc


@dataclass(frozen=True)
class Prediction:
    """Résultat d'une classification."""

    intent: Optional[Intent]
    score: float
    matched_pattern: str = ""


class ChatBot:
    """Chatbot à base d'intents."""

    def __init__(
        self,
        intents: Iterable[Intent],
        fallback: Iterable[str] = (),
        threshold: float = 0.4,
        seed: Optional[int] = None,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("Le seuil doit être dans l'intervalle ]0, 1].")
        self.intents = list(intents)
        if not self.intents:
            raise ValueError("Il faut au moins un intent.")
        tags = [intent.tag for intent in self.intents]
        duplicates = {tag for tag in tags if tags.count(tag) > 1}
        if duplicates:
            raise ValueError(f"Tags dupliqués : {sorted(duplicates)}")

        self.fallback = tuple(fallback) or DEFAULT_FALLBACK
        self.threshold = threshold
        self.history: list[tuple[str, str]] = []
        self.last_tag: Optional[str] = None
        self._rng = random.Random(seed)
        self._build_index()

    # ------------------------------------------------------------------ chargement
    @classmethod
    def from_json(cls, path: Optional[str | Path] = None, **kwargs) -> "ChatBot":
        """Charge les intents depuis un fichier JSON (par défaut : data/intents.json)."""
        file = Path(path) if path else DEFAULT_INTENTS_PATH
        with file.open(encoding="utf-8") as handle:
            data = json.load(handle)
        intents = [Intent.from_dict(item) for item in data["intents"]]
        return cls(intents, fallback=data.get("fallback", ()), **kwargs)

    # ------------------------------------------------------------------ indexation
    def _build_index(self) -> None:
        docs: list[tuple[int, str, list[str]]] = []
        for idx, intent in enumerate(self.intents):
            for pattern in intent.patterns:
                docs.append((idx, pattern, tokenize(pattern)))

        doc_freq: Counter[str] = Counter()
        for _, _, tokens in docs:
            doc_freq.update(set(tokens))

        total = len(docs)
        self._idf = {
            tok: math.log((1 + total) / (1 + freq)) + 1 for tok, freq in doc_freq.items()
        }
        self._vocab = list(self._idf)
        # Un mot inconnu pèse dans la norme de la question : cela pénalise le bruit.
        self._unknown_weight = 0.5 * max(self._idf.values())
        self._docs = [
            (idx, pattern, *self._vectorize(tokens)) for idx, pattern, tokens in docs
        ]

    def _vectorize(self, tokens: list[str]) -> tuple[dict[str, float], float]:
        counts = Counter(tokens)
        vector = {t: c * self._idf[t] for t, c in counts.items() if t in self._idf}
        squares = sum(w * w for w in vector.values())
        squares += sum(
            (c * self._unknown_weight) ** 2 for t, c in counts.items() if t not in self._idf
        )
        return vector, math.sqrt(squares)

    def _correct(self, tokens: list[str]) -> list[str]:
        """Corrige les fautes de frappe en s'appuyant sur le vocabulaire connu."""
        corrected = []
        for tok in tokens:
            if tok in self._idf or len(tok) < TYPO_MIN_LENGTH:
                corrected.append(tok)
                continue
            match = get_close_matches(tok, self._vocab, n=1, cutoff=0.8)
            corrected.append(match[0] if match else tok)
        return corrected

    # ------------------------------------------------------------------ prédiction
    def rank(self, text: str, k: int = 3) -> list[Prediction]:
        """Retourne les k intents les plus proches (score > 0), du meilleur au pire."""
        tokens = self._correct(tokenize(text))
        query_vec, query_norm = self._vectorize(tokens)
        if not query_vec or query_norm == 0:
            return []

        best: dict[int, tuple[float, str]] = {}
        for idx, pattern, doc_vec, doc_norm in self._docs:
            dot = sum(w * doc_vec.get(tok, 0.0) for tok, w in query_vec.items())
            if dot <= 0:
                continue
            score = dot / (query_norm * doc_norm)
            if idx not in best or score > best[idx][0]:
                best[idx] = (score, pattern)

        ordered = sorted(best.items(), key=lambda item: item[1][0], reverse=True)
        return [Prediction(self.intents[i], s, p) for i, (s, p) in ordered[:k]]

    def predict(self, text: str) -> Prediction:
        """Classe la question ; `intent` vaut None si le seuil n'est pas atteint."""
        ranked = self.rank(text, k=1)
        if not ranked:
            return Prediction(None, 0.0)
        top = ranked[0]
        if top.score >= self.threshold:
            return top
        return Prediction(None, top.score, top.matched_pattern)

    # ------------------------------------------------------------------ réponse
    def respond(self, text: str) -> str:
        """Retourne la réponse du bot et met à jour l'historique."""
        text = text.strip()
        if not text:
            self.last_tag = None
            return EMPTY_INPUT_REPLY

        prediction = self.predict(text)
        if prediction.intent is not None:
            reply = self._rng.choice(prediction.intent.responses)
            self.last_tag = prediction.intent.tag
        else:
            reply = self._rng.choice(self.fallback)
            self.last_tag = None
            hints = [
                p.intent.description or p.intent.tag
                for p in self.rank(text, k=3)
                if p.score >= SUGGESTION_MIN_SCORE
            ]
            if hints:
                reply += "\nTu parlais peut-être de : " + ", ".join(hints) + " ?"

        self.history.append((text, reply))
        return reply

    def topics(self) -> list[tuple[str, str]]:
        """Liste (tag, description) de tous les sujets connus."""
        return [(intent.tag, intent.description) for intent in self.intents]

    def reset(self) -> None:
        """Efface l'historique de conversation."""
        self.history.clear()
        self.last_tag = None
