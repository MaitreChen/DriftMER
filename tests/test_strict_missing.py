import unittest

import torch

from driftmer.data.iemocap import IemocapItem, leave_one_session_train_val_test_split
from driftmer.v1 import HyperDriftMER, make_mask


class StrictMissingTests(unittest.TestCase):
    def test_evaluation_masks_can_be_shared_across_model_seeds_without_being_repeated(self):
        batch = {"text": torch.empty(4, 6, 3)}
        first_generator = torch.Generator().manual_seed(41700)
        first = make_mask(batch, torch.device("cpu"), "random", 0.7, "bernoulli", first_generator)
        second_repeat = make_mask(batch, torch.device("cpu"), "random", 0.7, "bernoulli", first_generator)
        torch.manual_seed(9999)
        second_generator = torch.Generator().manual_seed(41700)
        same_protocol = make_mask(batch, torch.device("cpu"), "random", 0.7, "bernoulli", second_generator)
        self.assertTrue(torch.equal(first, same_protocol))
        self.assertFalse(torch.equal(first, second_repeat))

    def test_iemocap_validation_is_dialogue_grouped_and_test_is_held_out(self):
        items = []
        for session in range(1, 6):
            for dialog in range(12):
                for label in range(4):
                    items.append(IemocapItem(
                        f"Ses{session:02d}_d{dialog:02d}_u{label}",
                        f"Ses{session:02d}_d{dialog:02d}",
                        session,
                        "M",
                        label,
                    ))
        train, val, test = leave_one_session_train_val_test_split(items, 3, seed=1111)
        train_dialogs = {items[idx].dialog_id for idx in train}
        val_dialogs = {items[idx].dialog_id for idx in val}
        self.assertFalse(train_dialogs & val_dialogs)
        self.assertTrue(all(items[idx].session != 3 for idx in train + val))
        self.assertTrue(all(items[idx].session == 3 for idx in test))
        self.assertEqual({items[idx].label for idx in val}, {0, 1, 2, 3})

    def test_hidden_target_cannot_change_prediction(self):
        torch.manual_seed(7)
        for prior in ("learned_token", "zero", "observed_mean"):
            model = HyperDriftMER(4, proj_dim=16, hidden_dim=32, dropout=0.0, completion_prior=prior)
            model.eval()
            text = torch.randn(2, 3, 1024)
            audio = torch.randn(2, 3, 512)
            video = torch.randn(2, 3, 1024)
            speaker = torch.zeros(2, 3, dtype=torch.long)
            lengths = torch.tensor([3, 2])
            mask = torch.ones(2, 3, 3)
            mask[..., 0] = 0.0
            changed_text = text + 1000.0 * torch.randn_like(text)
            with torch.no_grad():
                first = model(text, audio, video, speaker, lengths, mask)["learned"]
                second = model(changed_text, audio, video, speaker, lengths, mask)["learned"]
            self.assertTrue(torch.equal(first, second), f"target leakage for prior={prior}")


if __name__ == "__main__":
    unittest.main()
