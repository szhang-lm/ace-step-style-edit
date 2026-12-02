"""Check baseline equivalence, reference dependence and gradient isolation."""

import unittest

import torch

from style_condition import StyleConditionEncoder, apply_style_condition


class StyleConditionTest(unittest.TestCase):
    """Small deterministic checks; these do not measure musical improvement."""

    def setUp(self):
        torch.manual_seed(12)
        self.model = StyleConditionEncoder(8, 12, 16, 6, 2)
        self.reference = torch.randn(2, 7, 8)
        self.text = torch.randn(2, 12)

    def test_initialization_preserves_baseline_and_non_caption_tokens(self):
        states = torch.randn(2, 6, 16)
        mask = torch.tensor([[0, 0, 1, 1, 0, 0], [0, 1, 1, 0, 0, 0]], dtype=torch.bool)
        residual = self.model(self.reference, self.text)
        self.assertTrue(torch.equal(apply_style_condition(states, mask, residual), states))
        altered = apply_style_condition(states, mask, torch.ones(2, 16))
        self.assertTrue(torch.equal(altered[~mask], states[~mask]))

    def test_pooling_ignores_order_but_uses_reference_content(self):
        code = self.model.encode(self.reference, self.text)
        reordered = self.model.encode(self.reference.flip(1), self.text)
        self.assertTrue(torch.allclose(code, reordered, atol=1e-6))
        changed = self.model.encode(self.reference + torch.randn_like(self.reference), self.text)
        self.assertFalse(torch.allclose(code, changed))

    def test_zero_strength_and_backpropagation(self):
        torch.nn.init.normal_(self.model.output.weight, std=0.01)
        baseline = self.model(self.reference, self.text, strength=0)
        self.assertTrue(torch.equal(baseline, torch.zeros_like(baseline)))
        loss = self.model(self.reference, self.text).square().mean()
        loss.backward()
        for parameter in self.model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(float(self.model.reference[1].weight.grad.abs().sum()), 0)

    def test_empty_reference_mask_rejected(self):
        with self.assertRaisesRegex(ValueError, "valid frame"):
            self.model(self.reference, self.text, torch.zeros(2, 7, dtype=torch.bool))

    def test_reference_delta_cannot_produce_text_only_residual(self):
        model = StyleConditionEncoder(8, 12, 16, 6, 2, reference_delta=True)
        torch.nn.init.normal_(model.output.weight, std=0.1)
        model.output.bias.data.fill_(10)
        empty = model(torch.zeros_like(self.reference), self.text)
        self.assertTrue(torch.equal(empty, torch.zeros_like(empty)))
        actual = model(self.reference, self.text)
        self.assertGreater(float(actual.abs().sum()), 0)
        self.assertTrue(torch.equal(model(self.reference, self.text, strength=0), empty))
        self.assertTrue(torch.allclose(actual, model(self.reference.flip(1), self.text), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
