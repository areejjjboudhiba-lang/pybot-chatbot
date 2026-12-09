import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot import ChatBot, Intent  # noqa: E402
from chatbot import cli  # noqa: E402
from chatbot.engine import DEFAULT_INTENTS_PATH, normalize, tokenize  # noqa: E402


class NormalizationTests(unittest.TestCase):
    def test_normalize_removes_accents_and_case(self):
        self.assertEqual(normalize("Génie LOGICIEL à l'été"), "genie logiciel a l'ete")

    def test_tokenize_drops_stopwords(self):
        self.assertEqual(tokenize("Qu'est-ce que le décorateur"), ["decorateur"])

    def test_tokenize_keeps_tokens_when_only_stopwords(self):
        self.assertTrue(tokenize("qui es tu"))


class IntentTests(unittest.TestCase):
    def test_rejects_empty_fields(self):
        with self.assertRaises(ValueError):
            Intent("", ("a",), ("b",))
        with self.assertRaises(ValueError):
            Intent("t", (), ("b",))
        with self.assertRaises(ValueError):
            Intent("t", ("a",), ())

    def test_from_dict_missing_key(self):
        with self.assertRaises(ValueError):
            Intent.from_dict({"tag": "x", "patterns": ["a"]})


class ChatBotConstructionTests(unittest.TestCase):
    def test_requires_intents(self):
        with self.assertRaises(ValueError):
            ChatBot([])

    def test_rejects_duplicate_tags(self):
        intent = Intent("a", ("x",), ("y",))
        with self.assertRaises(ValueError):
            ChatBot([intent, intent])

    def test_rejects_bad_threshold(self):
        with self.assertRaises(ValueError):
            ChatBot([Intent("a", ("x",), ("y",))], threshold=0)

    def test_from_json_custom_file(self):
        data = {"intents": [{"tag": "t", "patterns": ["ping"], "responses": ["pong"]}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "i.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            bot = ChatBot.from_json(path)
        self.assertEqual(bot.respond("ping"), "pong")


class DefaultDataTests(unittest.TestCase):
    def test_json_is_valid_and_complete(self):
        data = json.loads(DEFAULT_INTENTS_PATH.read_text(encoding="utf-8"))
        tags = [item["tag"] for item in data["intents"]]
        self.assertEqual(len(tags), len(set(tags)), "tags dupliqués")
        for item in data["intents"]:
            Intent.from_dict(item)  # lève ValueError si invalide


class ClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = ChatBot.from_json(seed=0)

    def assertTag(self, text, tag):
        prediction = self.bot.predict(text)
        got = prediction.intent.tag if prediction.intent else None
        self.assertEqual(got, tag, f"{text!r} -> {got} (score={prediction.score:.2f})")

    def test_expected_intents(self):
        cases = {
            "Bonjour": "greeting",
            "salut": "greeting",
            "merci beaucoup": "thanks",
            "au revoir": "goodbye",
            "c'est quoi un décorateur ?": "decorators",
            "Quelle est la différence entre liste et tuple ?": "list_vs_tuple",
            "comment lire un fichier en python": "files",
            "explique moi la programmation orientée objet": "classes",
            "how to handle exceptions with try except": "exceptions",
            "c'est quoi scrum": "agile_scrum",
            "les principes SOLID": "solid",
            "comment faire un diagramme de classes UML": "uml",
            "je veux écrire des tests unitaires": "testing",
            "git commit et push": "git",
            "raconte moi une blague": "jokes",
            "qui es-tu ?": "identity",
        }
        for text, tag in cases.items():
            with self.subTest(text=text):
                self.assertTag(text, tag)

    def test_typo_is_corrected(self):
        self.assertTag("c'est quoi un decorateure", "decorators")
        self.assertTag("explique les excepions", "exceptions")

    def test_gibberish_goes_to_fallback(self):
        self.assertTag("xqzv wplk", None)
        self.assertTag("quelle est la capitale de la France", None)

    def test_rank_is_sorted(self):
        ranking = self.bot.rank("tests unitaires python", k=3)
        scores = [item.score for item in ranking]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertLessEqual(len(ranking), 3)


class RespondTests(unittest.TestCase):
    def setUp(self):
        self.bot = ChatBot.from_json(seed=1)

    def test_empty_input(self):
        self.assertIn("écoute", self.bot.respond("   "))
        self.assertEqual(self.bot.history, [])

    def test_history_and_last_tag(self):
        self.bot.respond("bonjour")
        self.assertEqual(self.bot.last_tag, "greeting")
        self.assertEqual(len(self.bot.history), 1)
        self.bot.reset()
        self.assertEqual(self.bot.history, [])
        self.assertIsNone(self.bot.last_tag)

    def test_fallback_resets_last_tag(self):
        self.bot.respond("bonjour")
        self.bot.respond("xqzv wplk")
        self.assertIsNone(self.bot.last_tag)

    def test_fallback_gives_suggestion_when_close(self):
        strict = ChatBot.from_json(threshold=0.95, seed=1)
        reply = strict.respond("ma boucle ne marche pas du tout avec ce fichier")
        self.assertIn("peut-être", reply)
        self.assertIn("Boucles", reply)

    def test_same_seed_same_answers(self):
        a = ChatBot.from_json(seed=7)
        b = ChatBot.from_json(seed=7)
        self.assertEqual(a.respond("blague"), b.respond("blague"))

    def test_topics(self):
        topics = self.bot.topics()
        self.assertEqual(len(topics), len(self.bot.intents))


class CliTests(unittest.TestCase):
    def run_cli(self, inputs, argv=()):
        out = io.StringIO()
        with mock.patch("builtins.input", side_effect=inputs), redirect_stdout(out):
            code = cli.main(list(argv))
        return code, out.getvalue()

    def test_quit_command(self):
        code, out = self.run_cli(["/quit"])
        self.assertEqual(code, 0)
        self.assertIn("À bientôt", out)

    def test_conversation_and_topics(self):
        code, out = self.run_cli(["bonjour", "/topics", "/help", "/inconnu", "/q"])
        self.assertEqual(code, 0)
        self.assertIn("Sujets disponibles", out)
        self.assertIn("Commande inconnue", out)

    def test_goodbye_ends_session(self):
        _, out = self.run_cli(["au revoir"])
        self.assertIn("Bot >", out)

    def test_eof_exits_cleanly(self):
        code, _ = self.run_cli(EOFError())
        self.assertEqual(code, 0)

    def test_bad_intents_file(self):
        code, out = self.run_cli([], argv=["--intents", "/nonexistent.json"])
        self.assertEqual(code, 1)
        self.assertIn("Erreur", out)


if __name__ == "__main__":
    unittest.main()
