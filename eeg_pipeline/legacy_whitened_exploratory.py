"""Exploratory-only reader for the existing pre-E04-MVNN white EEG PT.

This interface never asserts physical units or strict Train-only preprocessing.
It deliberately does not alter the verified-BDF gate in eeg_pipeline.v4.
"""
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


EXPECTED_SPLIT_SHA = "0825f897f64bde8f9a06fdc559b3d2183ca3443e1dcf22cc63408e73c3b71026"
LABEL = "legacy_whitened_exploratory"


class LegacyWhitenedEEG(Dataset):
    def __init__(self, pt_path, split_manifest, split, channels=None, loaded_data=None,
                 allow_exploratory_holdout=False):
        if split not in ("Train", "Val", "Holdout"):
            raise ValueError("unknown E04 split")
        if split == "Holdout" and not allow_exploratory_holdout:
            raise ValueError("Holdout requires explicit exploratory-only opt-in")
        manifest_path = Path(split_manifest)
        if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != EXPECTED_SPLIT_SHA:
            raise ValueError("E04 split manifest hash mismatch")
        with manifest_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 16540 or len({r["image_index"] for r in rows}) != len(rows):
            raise ValueError("unexpected E04 stimulus index")
        data = loaded_data if loaded_data is not None else torch.load(pt_path, map_location="cpu", weights_only=False)
        eeg = np.asarray(data["eeg"])
        images = np.asarray(data["img"])
        sessions = np.asarray(data["session"])
        names = list(data["ch_names"])
        if eeg.shape != (16540, 4, 63, 250) or images.shape != (16540, 4):
            raise ValueError("unexpected legacy PT dimensions")
        if sessions.shape != (16540, 4):
            raise ValueError("unexpected session index")
        for row in rows:
            idx = int(row["image_index"])
            if row["stimulus_image_path"] != str(images[idx, 0]) or any(str(p) != row["stimulus_image_path"] for p in images[idx]):
                raise ValueError("E04 split and PT image pairing differ")
        if channels is None:
            channel_idx = list(range(63))
        else:
            if len(set(channels)) != len(channels) or any(name not in names for name in channels):
                raise ValueError("invalid selected channels")
            channel_idx = [names.index(name) for name in channels]
        raw_times = np.asarray(data["times"])
        if raw_times.shape != (300,):
            raise ValueError("unexpected untrimmed legacy time metadata")
        self.times = raw_times[-250:].copy()
        if not np.allclose(np.diff(self.times), 1/250, atol=1e-6):
            raise ValueError("legacy poststim time step mismatch")
        self.eeg = eeg
        self.loaded_data = data
        self.images = images
        self.sessions = sessions
        self.channel_names = [names[i] for i in channel_idx]
        self.channel_idx = channel_idx
        self.image_indices = [int(r["image_index"]) for r in rows if r["split"] == split]
        self.split = split
        self.representation = LABEL
        self.unit = "whitened_unitless"

    def __len__(self):
        return len(self.image_indices) * 4

    def __getitem__(self, index):
        image_index = self.image_indices[index // 4]
        trial_index = index % 4
        x = np.asarray(self.eeg[image_index, trial_index, self.channel_idx, :], dtype=np.float32)
        return {"eeg": torch.from_numpy(x), "image_index": image_index,
                "trial_index": trial_index, "session": int(self.sessions[image_index, trial_index]),
                "image_path": str(self.images[image_index, trial_index]),
                "representation": LABEL}
