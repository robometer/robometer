"""Exercise cache writes without downloading models or videos."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from datasets import Dataset

from robometer.data.scripts.preprocess_datasets import DataPreprocessConfig, DatasetPreprocessor


class TestCacheFilenames(TestCase):
    def test_camera_ids_stay_distinct_in_flat_cache(self):
        ids = ["ep0/front", "ep0/wrist", "ep0%2Ffront", "ep0_front"]
        dataset = Dataset.from_list([
            {"id": key, "frames_video": "sample.mp4", "task": "pick", "lang_vector": [0.0]} for key in ids
        ])
        config = DataPreprocessConfig(num_threads=2)
        processor = DatasetPreprocessor(config)
        # Exercise the embedding writer with small stand-ins for the two encoders.
        config.precompute_embeddings = True
        pixels = np.zeros((2, 4, 4, 3), dtype=np.uint8)
        with (
            TemporaryDirectory() as directory,
            patch("robometer.data.scripts.preprocess_datasets.decord.VideoReader") as reader,
            patch.object(processor, "_compute_video_embeddings", return_value=torch.ones(2, 3)),
            patch.object(processor, "_compute_text_embeddings", return_value=torch.ones(3)),
        ):
            reader.return_value.__len__.return_value = len(pixels)
            reader.return_value.get_batch.return_value.asnumpy.return_value = pixels
            result, _ = processor._process_individual_dataset(dataset, directory, "example/so101")

            self.assertEqual(list(result["id"]), ids)
            for column, folder in (("frames", "frames"), ("embeddings_path", config.embeddings_cache_dir)):
                paths = [Path(p) for p in result[column]]
                self.assertEqual(len(set(paths)), len(ids))
                for path in paths:
                    self.assertEqual(path.parent, Path(directory) / folder)
                    self.assertTrue(path.is_file())
            self.assertEqual(Path(result[-1]["frames"]).name, "trajectory_ep0_front.npz")
            with np.load(result[0]["frames"]) as data:
                np.testing.assert_array_equal(data["frames"], pixels)
