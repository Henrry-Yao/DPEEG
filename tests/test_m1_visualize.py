import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from eeg_pipeline.m1_visualize import plot_full_channels,plot_real_first_mean


class FullChannelPlotTest(unittest.TestCase):
    def test_all_channels_and_shared_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            real = np.zeros((63, 250), dtype=np.float32)
            predicted = np.ones_like(real)
            path = Path(tmp) / "synthetic_contract_only.png"
            result = plot_full_channels(predicted, [f"C{i}" for i in range(63)],
                                        np.arange(250) / 250, path, truth=real)
            self.assertEqual(result["channel_count"], 63)
            self.assertGreater(result["shared_y_limit"], 1.)
            with Image.open(path) as image:
                self.assertGreater(image.width, 100)
            triple=plot_real_first_mean(real,predicted,predicted/2,
                                        [f"C{i}" for i in range(63)],
                                        np.arange(250)/250,
                                        Path(tmp)/"synthetic_three_contract_only.png")
            self.assertEqual(triple["channel_count"],63)
            self.assertGreater(triple["shared_y_limit"],1.)


if __name__ == "__main__":
    unittest.main()
