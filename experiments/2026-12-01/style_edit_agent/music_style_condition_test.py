"""Check whole-recording coverage and actual ACE condition replacement."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from music_style_condition import (MusicStyleConditioner, TextStyleConditioner, FrozenMertConditioner, recording_windows,
                                   replace_style_caption, music_style_encoder_hook)


class MusicStyleConditionTest(unittest.TestCase):
    def test_frozen_condition_preserves_mask_and_hooks_without_parameters(self):
        module = FrozenMertConditioner(layer=1, feature_dim=6, output_dim=8).eval()
        self.assertEqual(len(list(module.parameters())), 0)
        features = torch.randn(1, 3, 2, 6)
        mask = torch.tensor([[1, 1, 0]], dtype=torch.bool)
        changed = features.clone()
        changed[:, -1] += 100
        self.assertTrue(torch.equal(module(features, mask), module(changed, mask)))
        states, attention = torch.randn(1, 5, 8), torch.ones(1, 5, dtype=torch.bool)
        class Encoder(nn.Module):
            def forward(self): return states, attention
        model = SimpleNamespace(encoder=Encoder())
        expected = replace_style_caption(states,attention,torch.zeros_like(attention),module(features,mask))
        with music_style_encoder_hook(model,module,features,neutral_caption="",segment_mask=mask):
            actual = model.encoder()
        self.assertTrue(torch.equal(actual[0],expected[0]))
        self.assertTrue(torch.equal(actual[1],expected[1]))

    def test_text_adapter_has_matched_shape_capacity_and_text_dependence(self):
        torch.manual_seed(33)
        audio = MusicStyleConditioner(12, 3, 16, 4, 2, 4, 20)
        text = TextStyleConditioner(8, 12, 16, 4, 2, 4, 20)
        self.assertEqual(sum(p.numel() for p in audio.parameters()) -
                         sum(p.numel() for p in text.parameters()), 2)
        features = torch.randn(1, 10, 8)
        output = text(features)
        self.assertEqual(output.shape, (1, 4, 20))
        self.assertFalse(torch.allclose(output, text(features * 0)))
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in text.parameters()))

    def test_all_audio_and_tail_are_covered(self):
        windows = recording_windows(173, 10, seconds=5)
        self.assertEqual(windows, [(0, 50), (50, 100), (100, 150), (150, 173)])
        self.assertEqual(sum(right - left for left, right in windows), 173)

    def test_target_audio_is_excluded_without_dropping_the_recording(self):
        windows = recording_windows(200, 10, seconds=5, excluded=[(4, 8), (7, 10)])
        self.assertEqual(windows, [(0, 40), (100, 150), (150, 200)])
        self.assertFalse(any(left < 100 and right > 40 for left, right in windows))

    def test_valid_audio_changes_tokens_but_padding_does_not(self):
        torch.manual_seed(21)
        module = MusicStyleConditioner(12, 3, 16, 4, 2, 4, 20).eval()
        features = torch.randn(1, 6, 3, 12)
        mask = torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.bool)
        actual = module(features, mask)
        padding = features.clone()
        padding[:, -1] += 100
        self.assertTrue(torch.allclose(actual, module(padding, mask), atol=1e-6))
        changed = features.clone()
        changed[:, 0] = 0
        self.assertFalse(torch.allclose(actual, module(changed, mask), atol=1e-6))
        actual.square().mean().backward()
        for parameter in module.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(float(module.blocks[0].cross_attention.in_proj_weight.grad.abs().sum()), 0)

    def test_caption_is_removed_and_lyrics_preserved(self):
        states = torch.arange(2 * 6 * 4).reshape(2, 6, 4).float()
        mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.bool)
        caption = torch.tensor([[0, 0, 1, 1, 0, 0], [0, 0, 0, 1, 1, 0]], dtype=torch.bool)
        audio = torch.full((2, 3, 4), -10.0)
        output, output_mask = replace_style_caption(states, mask, caption, audio)
        self.assertTrue(torch.equal(output[0, :2], states[0, :2]))
        self.assertTrue(torch.equal(output[1, :3], states[1, :3]))
        self.assertTrue(torch.equal(output[0, 2:5], audio[0]))
        self.assertTrue(torch.equal(output_mask.sum(1), torch.tensor([5, 6])))
        self.assertTrue(torch.equal(output[~output_mask], torch.zeros_like(output[~output_mask])))

    def test_hook_and_direct_training_use_identical_replacement(self):
        states = torch.randn(1, 6, 20)
        mask = torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.bool)

        class Encoder(nn.Module):
            def forward(self, text_attention_mask):
                return states, mask

        model = SimpleNamespace(encoder=Encoder())
        module = MusicStyleConditioner(12, 3, 16, 4, 2, 4, 20).eval()
        features = torch.randn(1, 5, 3, 12)
        text = torch.tensor([[1, 1, 0]], dtype=torch.bool)
        caption = torch.zeros_like(mask)
        expected = replace_style_caption(states, mask, caption, module(features))
        with music_style_encoder_hook(model, module, features, neutral_caption=""):
            actual = model.encoder(text_attention_mask=text)
        self.assertTrue(torch.allclose(actual[0], expected[0], atol=1e-6))
        self.assertTrue(torch.equal(actual[1], expected[1]))
        restored = model.encoder(text_attention_mask=text)
        self.assertTrue(torch.equal(restored[0], states))

        with self.assertRaisesRegex(ValueError, "empty style caption"):
            with music_style_encoder_hook(model, module, features, neutral_caption="Jazz"):
                pass


if __name__ == "__main__":
    unittest.main()
