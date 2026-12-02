"""Meaningful checks for the independent reference-training objective."""

import unittest

import torch

from train_style_representation import batch_views, retention_loss


class ReferenceRetentionTest(unittest.TestCase):
    def test_correct_reference_beats_permuted_teacher(self):
        target = torch.eye(4)
        correct = retention_loss(target, target)[0]
        incorrect = retention_loss(target, target.roll(1, 0))[0]
        self.assertLess(float(correct), float(incorrect))

    def test_objective_has_finite_nonzero_gradients(self):
        predicted = torch.randn(4, 12, requires_grad=True)
        target = torch.randn(4, 12)
        retention_loss(predicted, target)[0].backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertGreater(float(predicted.grad.abs().sum()), 0)

    def test_training_views_are_disjoint_and_padding_masked(self):
        records = [torch.arange(6).float()[:, None, None].expand(6, 13, 1536).clone()]
        values, mask, target = batch_views(records, [0], step=0, rank=0, device="cpu")
        present = values[0, mask[0], 0, 0]
        absent = torch.tensor([i for i in range(6) if i not in present.tolist()]).float()
        self.assertEqual(len(present), 3)
        self.assertAlmostEqual(float(target[0, 0]), float(absent.mean()))


if __name__ == "__main__":
    unittest.main()
