import unittest
from pathlib import Path
from sentiment import clean_text, prepare_reviews, train_all_models, contributions

SAMPLE = Path(__file__).with_name("demo.csv").read_bytes()


class ReviewTests(unittest.TestCase):
    def test_negation(self):
        self.assertEqual(clean_text("<i>Wasn’t</i> great!"), "was not great")
        self.assertEqual(clean_text("Can't say I won't"), "can not say i will not")

    def test_duplicates_and_bad_data(self):
        self.assertEqual(len(prepare_reviews(SAMPLE + SAMPLE.splitlines()[1] + b"\n")), 24)
        for invalid in (b"x,y\na,b", SAMPLE + b"Film,unknown", SAMPLE + b" ,positive",
                        SAMPLE + b"The ending was worth the wait,negative",
                        b"review,sentiment\nshort,positive"):
            with self.assertRaises(ValueError):
                prepare_reviews(invalid)

    def test_models_and_explanation(self):
        tf, models, _, _ = train_all_models(SAMPLE)
        self.assertEqual(len(models), 3)
        self.assertIn("not", tf.vocabulary_)
        a, b = tf.transform(["worth the wait", "not worth the wait"])
        self.assertTrue((a != b).nnz)
        lr = models["Logistic Regression"]["model"]
        terms = contributions("not worth the wait", tf, lr)
        self.assertAlmostEqual(sum(t[1] for t in terms)+lr.intercept_[0], lr.decision_function(b)[0])
        for result in models.values():
            self.assertEqual(result["cm"].sum(), 5)


    def test_reproducible_cross_validation(self):
        from evaluate import evaluate
        report = evaluate(SAMPLE, folds=3)
        self.assertEqual(report, evaluate(SAMPLE, folds=3))
        self.assertEqual(report["reviews"], 24)
        for model in report["metrics"].values():
            self.assertTrue(0 <= model["balanced_accuracy"]["mean"] <= 1)
            self.assertGreaterEqual(model["log_loss"]["mean"], 0)
        with self.assertRaises(ValueError):
            evaluate(SAMPLE, folds=1)
