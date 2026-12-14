import unittest


class AppTests(unittest.TestCase):
    def test_app_import_and_construction(self):
        import app

        self.assertIsNotNone(app.demo)
        self.assertEqual(len(app.SYNTHETIC_PROFILES), 3)

    def test_all_synthetic_profiles(self):
        import app

        for name, values in app.SYNTHETIC_PROFILES.items():
            result = app.SERVICE.predict(values)
            self.assertIn(result["prediction"], (0, 1), name)
            self.assertGreaterEqual(result["probability"], 0)
            self.assertLessEqual(result["probability"], 1)


if __name__ == "__main__":
    unittest.main()
