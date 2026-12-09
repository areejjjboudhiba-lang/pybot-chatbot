"""Interface en ligne de commande de PyBot."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from .engine import ChatBot

BANNER = (
    "=== PyBot : assistant Python & génie logiciel ===\n"
    "Pose ta question en français ou en anglais.\n"
    "Commandes : /topics (sujets), /help (aide), /quit (quitter)"
)
HELP = "Exemples : « c'est quoi un décorateur ? », « how to read a file », « explique SOLID »."
QUIT_COMMANDS = {"/quit", "/exit", "/q"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pybot", description="Chatbot Python & génie logiciel")
    parser.add_argument("--intents", help="chemin d'un fichier intents.json personnalisé")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="seuil de confiance entre 0 et 1 (défaut : 0.4)",
    )
    return parser


def run_command(bot: ChatBot, command: str) -> bool:
    """Exécute une commande /xxx. Retourne False si l'on doit quitter."""
    if command in QUIT_COMMANDS:
        print("Bot > À bientôt !")
        return False
    if command == "/help":
        print(f"Bot > {HELP}")
    elif command == "/topics":
        print("Bot > Sujets disponibles :")
        for tag, description in bot.topics():
            print(f"   - {description or tag}")
    else:
        print("Bot > Commande inconnue. Tape /help.")
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bot = ChatBot.from_json(args.intents, threshold=args.threshold)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Erreur de chargement des intents : {exc}")
        return 1

    print(BANNER)
    while True:
        try:
            line = input("Toi > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            if not run_command(bot, line.lower()):
                break
            continue
        print(f"Bot > {bot.respond(line)}")
        if bot.last_tag == "goodbye":
            break
    return 0
