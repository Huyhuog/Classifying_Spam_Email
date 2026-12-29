import unittest

from src.preprocessing import clean_new_email, clean_text


class CleanTextTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean_text("Subject: WIN <b>$100</b>!!"), "win 100")

    def test_empty_new_email(self):
        with self.assertRaises(ValueError):
            clean_new_email("Subject: ???")

    def test_wrong_type(self):
        with self.assertRaises(TypeError):
            clean_text(None)


if __name__ == "__main__":
    unittest.main()
