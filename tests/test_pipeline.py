"""Offline CPU checks for the data, attention block and scan-level evaluation."""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Training"))
from dataset import ChallengeDataset, original_scan
from model import eca_nfnet_l0
from train import valid_one_epoch


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_original_slice_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            for challenge, name in [(1, "OriginalDatauncompressed"), (2, "dataset")]:
                base = Path(tmp) / f"challenge{challenge}_data"
                selected = base / "preprocessed" / "scan"
                original = base / name / "scan"
                self.assertEqual(original_scan(selected), original)
                original.mkdir(parents=True)
                for i in (1, 2):
                    cv2.imwrite(
                        str(original / f"{i}.jpg"),
                        np.full((8, 8, 3), i * 80, dtype=np.uint8),
                    )
                df = pd.DataFrame(
                    [{"Path": str(selected), "Range": "[1, 3]", "Label": 1}]
                )
                item = ChallengeDataset(df, batch_size=2)[0]
                self.assertEqual(item["image"].shape, (2, 3, 8, 8))
                self.assertTrue(torch.all(item["label"] == 1))
                with self.assertRaisesRegex(ValueError, "short range"):
                    ChallengeDataset(df, batch_size=3)[0]

    def test_slice_logits(self):
        model = eca_nfnet_l0(pretrained=False).eval()
        with torch.inference_mode():
            logits = model(torch.zeros(2, 3, 64, 64))
        self.assertEqual(logits.shape, (2, 1))
        self.assertTrue(torch.isfinite(logits).all())

    def test_scan_voting(self):
        # One dissenting slice per scan. Mean probabilities still classify both scans.
        batch = {
            "image": torch.tensor([-4.0, -4.0, 2.0, 4.0, 4.0, -2.0]).view(
                2, 3, 1, 1, 1
            ),
            "label": torch.tensor([0.0, 1.0]).view(2, 1, 1).expand(2, 3, 1),
        }
        model = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(1, 1, bias=False)
        )
        torch.nn.init.ones_(model[1].weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        _, f1, auc = valid_one_epoch(
            optimizer, torch.nn.BCEWithLogitsLoss(), model, [batch], "cpu", 1
        )
        self.assertEqual((f1, auc), (1.0, 1.0))
