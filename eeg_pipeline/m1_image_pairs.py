"""Stimulus-level image/EEG pairs for M1.3 Train or Val only.

The historical DPEEG PT remains the only EEG source and is never copied.
"""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from eeg_pipeline.dpeeg import DPEEGProcessedDataset, LABEL


class StimulusImageEEG(Dataset):
    def __init__(self, eeg_dataset, image_root, image_transform):
        if not isinstance(eeg_dataset, DPEEGProcessedDataset):
            raise TypeError("expected E06 DPEEG dataset")
        if eeg_dataset.split not in ("Train", "Val") or eeg_dataset.representation != LABEL:
            raise ValueError("only exploratory E04 Train/Val is allowed")
        self.eeg_dataset = eeg_dataset
        self.image_root = Path(image_root).resolve()
        self.image_transform = image_transform

    def __len__(self):
        return len(self.eeg_dataset.image_indices)

    def __getitem__(self, index):
        image_index = self.eeg_dataset.image_indices[index]
        image_paths = self.eeg_dataset.images[image_index]
        if any(str(path) != str(image_paths[0]) for path in image_paths):
            raise ValueError("same-stimulus trials have different images")
        path = (self.image_root / str(image_paths[0])).resolve()
        path.relative_to(self.image_root)
        with Image.open(path) as file:
            image = self.image_transform(file.convert("RGB"))
        trials = np.asarray(self.eeg_dataset.eeg[image_index], dtype=np.float32)
        if trials.shape != (4, 63, 250) or not np.isfinite(trials).all():
            raise ValueError("invalid four-trial EEG")
        return {"image": image, "eeg_trials": torch.from_numpy(trials.copy()),
                "image_index": image_index, "image_path": str(image_paths[0]),
                "unit": "whitened_unitless"}
