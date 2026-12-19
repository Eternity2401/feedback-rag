from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest


class DashboardTest(unittest.TestCase):
    def test_saved_examples_without_secrets(self):
        app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertGreater(len(app.selectbox[0].options), 0)
        app.selectbox[0].set_value(1).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value, 1)
