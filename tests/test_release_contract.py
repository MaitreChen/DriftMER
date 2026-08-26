import inspect
import unittest

from driftmer import HyperDriftMER
from driftmer.v1 import sample_mask


class ReleaseContractTests(unittest.TestCase):
    def test_model_is_importable(self):
        self.assertTrue(inspect.isclass(HyperDriftMER))

    def test_no_prediction_ensemble_api(self):
        parameters = inspect.signature(HyperDriftMER.forward).parameters
        self.assertNotIn("ensemble", parameters)
        self.assertNotIn("logits_list", parameters)

    def test_bernoulli_mask_keeps_at_least_one_modality(self):
        import torch

        generator = torch.Generator().manual_seed(7)
        mask = sample_mask(16, 20, torch.device("cpu"), 0.99, "bernoulli", generator)
        self.assertTrue(torch.all(mask.sum(dim=-1) >= 1))


if __name__ == "__main__":
    unittest.main()
