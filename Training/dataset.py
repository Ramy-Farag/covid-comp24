"""Load original CT slices from the scan ranges selected in step0."""

import ast
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def original_scan(path):
    """Map a preprocessed scan directory back to its original JPEGs."""
    path = Path(path)
    for parent in path.parents:
        if parent.name == "preprocessed":
            source = (
                "OriginalDatauncompressed"
                if parent.parent.name.startswith("challenge1")
                else "dataset"
            )
            return parent.with_name(source) / path.relative_to(parent)
    return path


class ChallengeDataset(Dataset):
    """Each item contains batch_size slices sampled from a single scan."""

    def __init__(self, df, transforms=None, batch_size=16):
        self.img_paths = df["Path"].tolist()
        self.labels = df["Label"].values
        self.transforms = transforms
        self.ranges = df["Range"].apply(ast.literal_eval).tolist()
        self.batch_size = batch_size
        if batch_size < 1:
            raise ValueError("Select at least one slice per scan.")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = original_scan(self.img_paths[idx])
        start, stop = self.ranges[idx]
        indices = np.arange(start, stop)
        if start < 0 or len(indices) < self.batch_size:
            raise ValueError(
                f"Scan {idx} has an invalid or short range {start}..{stop}. "
                f"Need {self.batch_size} distinct slices."
            )
        if len(indices) > self.batch_size:
            indices = np.sort(
                np.random.choice(indices, size=self.batch_size, replace=False)
            )

        images = []
        for i in indices:
            filename = path / f"{i}.jpg"
            image = cv2.imread(str(filename))
            if image is None:
                raise OSError(
                    f"Cannot read slice {i} of scan {idx}. Check the data root and rerun filtering."
                )
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if self.transforms:
                image = self.transforms(image=image)["image"]
            else:
                image = torch.from_numpy(image).permute(2, 0, 1).float() / 255
            images.append(image)

        return {
            "image": torch.stack(images),
            "label": torch.full((self.batch_size, 1), float(self.labels[idx])),
        }
