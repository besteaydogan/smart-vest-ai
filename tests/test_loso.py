from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from loso_testi import archived_results, run_loso
from preprocess import sisfall_recordings


class LosoTests(TestCase):
    def test_recordings_keep_full_ids_and_exclude_conflicting_names(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for subject in ("SA01", "SE01"):
                (root / subject).mkdir()
                (root / subject / f"D01_{subject}_R01.txt").touch()
            ambiguous = root / "SA01" / "D01_SE01_R01.txt"
            ambiguous.touch()

            recordings, excluded = sisfall_recordings(root)

            self.assertEqual([subject for _, _, subject in recordings], ["SA01", "SE01"])
            self.assertEqual(excluded, [ambiguous])

    def test_loso_reports_each_participant_and_all_test_windows(self):
        rng = np.random.default_rng(42)
        subjects = np.repeat(["SA01", "SA02", "SE01"], 8)
        labels = np.array([0, 1] * 8 + [0] * 8)
        features = rng.normal(size=(len(labels), 28)) + labels[:, None]

        with redirect_stdout(StringIO()):
            folds = run_loso(features, labels, subjects, jobs=1)

        self.assertEqual([fold["participant"] for fold in folds], ["SA01", "SA02", "SE01"])
        self.assertEqual(sum(fold["windows"] for fold in folds), len(labels))
        self.assertEqual(folds[-1]["tp"] + folds[-1]["fn"], 0)

    def test_archived_outcomes_reproduce_the_documented_f1_scores(self):
        output = StringIO()
        with redirect_stdout(output):
            archived_results()

        self.assertIn("mean accuracy 98.15% | mean F1 77.28%", output.getvalue())
        self.assertIn("3537 files | F1 92.13%", output.getvalue())
