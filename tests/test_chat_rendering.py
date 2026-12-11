from pathlib import Path
import unittest


TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "index.html"


class ChatRenderingSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = TEMPLATE.read_text(encoding="utf-8")

    def test_user_message_is_inserted_as_text(self):
        self.assertIn('$("<span>").text(rawText)', self.template)
        self.assertIn('$("#chatbox").append(userBubble)', self.template)
        self.assertNotIn("'<p class=\"userText\"><span>' + rawText", self.template)

    def test_bot_response_is_inserted_as_text(self):
        self.assertIn('$("<span>").text(data)', self.template)
        self.assertIn('$("#chatbox").append(botBubble)', self.template)
        self.assertNotIn("'<p class=\"botText\"><span>' + data", self.template)


if __name__ == "__main__":
    unittest.main()
