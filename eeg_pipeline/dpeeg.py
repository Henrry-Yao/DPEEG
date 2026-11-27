"""Active E06 route for existing DPEEG/THINGS-EEG2 processed PT data.

The source is already MVNN-whitened before E04's split. This API is therefore
exploratory-only and cannot return physical-voltage EEG or certify strict
Train-only upstream preprocessing. Raw-BDF code in v4.py is not used here.
"""
from .legacy_whitened_exploratory import LegacyWhitenedEEG, LABEL, EXPECTED_SPLIT_SHA


class DPEEGProcessedDataset(LegacyWhitenedEEG):
    """[C,250] single-trial EEG in the historical 63-channel PT ordering."""
    pass


__all__ = ["DPEEGProcessedDataset", "LABEL", "EXPECTED_SPLIT_SHA"]
