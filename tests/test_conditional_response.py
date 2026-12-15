import io
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.conditional_response import ConditionalResponseBank


def fixed_bank(order, users, mean, inverse, lower=-1.0, upper=1.0):
    bank = ConditionalResponseBank(order, group_bins=1)
    items = mean.shape[0]
    bank.means = mean.unsqueeze(0).repeat(3, 1, 1)
    bank.inverse_cholesky = inverse.unsqueeze(0).repeat(3, 1, 1, 1)
    bank.lower_bounds = torch.full((1, 3, items, order), lower)
    bank.upper_bounds = torch.full_like(bank.lower_bounds, upper)
    bank.band_values = torch.tensor([0.1], dtype=torch.float64)
    bank.user_folds = torch.arange(users) % 3
    bank.user_groups = torch.zeros(users, dtype=torch.long)
    bank.active_users = torch.ones(users, dtype=torch.bool)
    bank.valid_cells = torch.ones(3, dtype=torch.bool)
    return bank


class ConditionalResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_triangular_conditioning_removes_predicted_higher_order(self):
        mean = torch.tensor([[2.0, 3.0]])
        inverse = torch.tensor([[[0.5, 0.0], [-1.0 / 6.0, 1.0 / 3.0]]])
        bank = fixed_bank(2, 2, mean, inverse)
        response = torch.tensor([[[4.0, 4.0]], [[4.0, 7.0]]])
        actual = bank.innovations([0, 1], response)
        expected = torch.tensor([[[1.0, 0.0]], [[1.0, 1.0]]])
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)

    def test_strong_weak_classification_drives_signed_bounded_filter(self):
        bank = fixed_bank(1, 5, torch.zeros(1, 1), torch.ones(1, 1, 1))
        response = torch.tensor([[[-2.0]], [[-1.0]], [[0.0]], [[1.0]], [[2.0]]])
        actual = bank.transform(np.arange(5), response)
        expected = torch.tanh(torch.tensor([[[-1.0]], [[0.0]], [[0.0]], [[0.0]], [[1.0]]]))
        torch.testing.assert_close(actual, expected)
        self.assertEqual(bank.classify(np.arange(5), response).flatten().tolist(), [-1, 0, 0, 0, 1])
        self.assertTrue(bool((actual.abs() <= 1).all()))

    @staticmethod
    def references():
        rng = np.random.default_rng(813)
        first = rng.uniform(0.1, 1.0, size=(96, 4, 1))
        second = 0.8 * first + rng.uniform(0.0, 0.15, size=(96, 4, 1))
        third = 0.6 * second + rng.uniform(0.0, 0.1, size=(96, 4, 1))
        responses = torch.tensor(
            np.concatenate([first, second, third], axis=2), dtype=torch.float32
        )
        lengths = rng.integers(1, 30, size=96)
        popularity = rng.uniform(0, 50, size=96)
        return responses, lengths, popularity

    def test_fit_calibration_target_users_are_disjoint(self):
        responses, lengths, popularity = self.references()
        bank = ConditionalResponseBank(3, fit_cap=10, calibration_cap=9)
        bank.fit(lambda users: responses[users], lengths, popularity, batch_size=7)
        for cell in bank.metadata["cells"]:
            fit_users, calibration_users = set(cell["fit_users"]), set(cell["calibration_users"])
            self.assertFalse(fit_users & calibration_users)
            self.assertTrue(all(int(bank.user_folds[u]) == cell["fit_fold"] for u in fit_users))
            self.assertTrue(
                all(int(bank.user_folds[u]) == cell["calibration_fold"] for u in calibration_users)
            )
            self.assertNotEqual(cell["target_fold"], cell["fit_fold"])
            self.assertNotEqual(cell["target_fold"], cell["calibration_fold"])
            self.assertLessEqual(len(fit_users), 10)
            self.assertLessEqual(len(calibration_users), 9)

    def test_fit_and_scoring_are_deterministic_and_batch_invariant(self):
        responses, lengths, popularity = self.references()
        first = ConditionalResponseBank(3, fit_cap=12, calibration_cap=10)
        second = ConditionalResponseBank(3, fit_cap=12, calibration_cap=10)
        first.fit(lambda users: responses[users], lengths, popularity, batch_size=5)
        second.fit(lambda users: responses[users], lengths, popularity, batch_size=13)
        self.assertEqual(first.metadata, second.metadata)
        for name, value in first.named_buffers():
            torch.testing.assert_close(value, dict(second.named_buffers())[name])
        users = torch.arange(len(responses))
        expected = first.transform(users, responses, band=0.2)
        pieces = [
            first.transform(users[i : i + 11], responses[i : i + 11], band=0.2)
            for i in range(0, len(users), 11)
        ]
        torch.testing.assert_close(torch.cat(pieces), expected)

    def test_target_fold_response_changes_do_not_change_its_background(self):
        responses, lengths, popularity = self.references()
        original = ConditionalResponseBank(3, fit_cap=12, calibration_cap=10)
        original.fit(lambda users: responses[users], lengths, popularity)
        changed = responses.clone()
        changed[original.user_folds == 0] += 100.0
        rebuilt = ConditionalResponseBank(3, fit_cap=12, calibration_cap=10)
        rebuilt.fit(lambda users: changed[users], lengths, popularity)
        groups = original.means.shape[0] // 3
        torch.testing.assert_close(original.means[:groups], rebuilt.means[:groups])
        torch.testing.assert_close(
            original.inverse_cholesky[:groups], rebuilt.inverse_cholesky[:groups]
        )
        torch.testing.assert_close(
            original.lower_bounds[:, :groups], rebuilt.lower_bounds[:, :groups]
        )
        torch.testing.assert_close(
            original.upper_bounds[:, :groups], rebuilt.upper_bounds[:, :groups]
        )

    def test_export_and_plain_state_dict_roundtrip(self):
        responses, lengths, popularity = self.references()
        bank = ConditionalResponseBank(3, fit_cap=10, calibration_cap=9)
        bank.fit(lambda users: responses[users], lengths, popularity)
        stream = io.BytesIO()
        torch.save(bank.export_state(), stream)
        stream.seek(0)
        restored = ConditionalResponseBank.from_export(torch.load(stream, weights_only=True))
        plain = ConditionalResponseBank(3)
        plain.load_state_dict(bank.state_dict(), strict=True)
        for candidate in (restored, plain):
            self.assertEqual(candidate.metadata, bank.metadata)
            self.assertEqual(candidate.get_config(), bank.get_config())
            torch.testing.assert_close(
                candidate.transform([2, 9], responses[[2, 9]]),
                bank.transform([2, 9], responses[[2, 9]]),
            )

    def test_empty_and_degenerate_background_are_neutral_and_finite(self):
        zeros = torch.zeros(12, 3, 2)
        bank = ConditionalResponseBank(2)
        bank.fit(lambda users: zeros[users], np.zeros(12), np.zeros(12))
        torch.testing.assert_close(bank.transform(np.arange(12), zeros), zeros)
        self.assertFalse(bool(bank.valid_cells.any()))
        bank.fit(lambda users: zeros[users], np.ones(12), np.ones(12))
        actual = bank.transform(np.arange(12), zeros)
        self.assertTrue(bool(torch.isfinite(bank.inverse_cholesky).all()))
        torch.testing.assert_close(actual, zeros)

    def test_too_few_users_do_not_reuse_target_as_reference(self):
        values = torch.ones(2, 3, 2)
        bank = ConditionalResponseBank(2)
        bank.fit(lambda users: values[users], np.ones(2), np.ones(2))
        torch.testing.assert_close(bank.transform([0, 1], values), torch.zeros_like(values))
        self.assertFalse(bool(bank.valid_cells[bank.user_folds].any()))

    def test_inactive_users_are_neutral_even_with_nonzero_input(self):
        bank = fixed_bank(1, 2, torch.zeros(1, 1), torch.ones(1, 1, 1))
        bank.active_users[1] = False
        response = torch.tensor([[[3.0]], [[3.0]]])
        self.assertGreater(float(bank.transform([0, 1], response)[0]), 0)
        self.assertEqual(float(bank.transform([0, 1], response)[1]), 0)
        self.assertEqual(int(bank.classify([0, 1], response)[1]), 0)

    def test_unknown_band_and_nonfinite_references_fail_explicitly(self):
        bank = fixed_bank(1, 1, torch.zeros(1, 1), torch.ones(1, 1, 1))
        with self.assertRaises(ValueError):
            bank.transform([0], torch.zeros(1, 1, 1), band=0.3)
        with self.assertRaises(ValueError):
            ConditionalResponseBank(1).fit(
                lambda users: torch.full((len(users), 2, 1), float("nan")),
                np.ones(9),
                np.ones(9),
            )

    def test_nonfinite_band_and_scoring_inputs_fail_explicitly(self):
        bank = fixed_bank(1, 1, torch.zeros(1, 1), torch.ones(1, 1, 1))
        for band in (float("nan"), float("inf"), float("-inf")):
            for operation in (bank.transform, bank.classify):
                with self.subTest(band=band, operation=operation.__name__):
                    with self.assertRaises(ValueError):
                        operation([0], torch.zeros(1, 1, 1), band=band)
        for value in (float("nan"), float("inf"), float("-inf")):
            for operation in (bank.transform, bank.classify, bank.innovations):
                with self.subTest(value=value, operation=operation.__name__):
                    with self.assertRaises(ValueError):
                        operation([0], torch.full((1, 1, 1), value))

    def test_reference_conversion_overflow_fails_explicitly(self):
        with self.assertRaises(ValueError):
            ConditionalResponseBank(1).fit(
                lambda users: torch.full((len(users), 2, 1), 1e100, dtype=torch.float64),
                np.ones(9),
                np.ones(9),
            )


if __name__ == "__main__":
    unittest.main()
