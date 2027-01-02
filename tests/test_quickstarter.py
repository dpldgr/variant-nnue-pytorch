from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import features
import model
import nnue_dataset
import serialize
import variant
from generic_fixtures import PROFILES, packed


class QuickStarterTest(unittest.TestCase):
    def test_native_features_move_one_hand_slot_to_the_board(self):
        profile = PROFILES['no-reference']
        config = variant.VariantConfig.from_dict(profile)
        board = [(8, 1, 0), (55, 1, 1)]
        before = ((64, 64), board, 0, 0, 0, {(2, 0): 2})
        after = ((64, 64), board + [(18, 2, 0)], 1, 0, 0, {(2, 0): 1})
        with tempfile.TemporaryDirectory() as root:
            for index, row in enumerate((before, after)):
                path = Path(root) / f'{index}.bin'
                path.write_bytes(packed(profile, row))
                provider = nnue_dataset.PrpSparseBatchProvider('A', str(path), 1, config=config)
                try:
                    batch = next(provider)
                    for perspective, channel in enumerate((2, 4)):
                        actual = set(batch[channel][0][batch[channel][0] >= 0].tolist())
                        expected = {
                            (sq if not perspective else sq % 8 + (7 - sq // 8) * 8)
                            + (2 * kind + (owner ^ perspective)) * 64
                            for sq, kind, owner in row[1]
                        }
                        hand_base = 64 * config.PIECES + (4 + perspective) * config.POCKETS
                        expected.update(range(hand_base, hand_base + 2 - index))
                        self.assertEqual(actual, expected)
                finally:
                    provider.close()

    def test_export_and_reload_both_head_counts_and_activations(self):
        feature_set = features.get_feature_set_from_name('A')
        for num_heads in (1, 8):
            for activation in model.QUICK_ACTIVATIONS:
                with self.subTest(num_heads=num_heads, activation=activation), tempfile.TemporaryFile() as stream:
                    original = model.QuickStarter(feature_set, activation=activation, num_heads=num_heads)
                    stream.write(serialize.NNUEWriter(original).buf)
                    stream.seek(0)
                    restored = serialize.NNUEReader(stream, feature_set).model
                    self.assertEqual(restored.activation, activation)
                    self.assertEqual(restored.num_ls_buckets, num_heads)
                    for name, scale in (('input', model.QUICK_INPUT_SCALE),
                                        ('output', model.QUICK_OUTPUT_SCALE)):
                        for key in ('weight', 'bias'):
                            expected = getattr(getattr(original, name), key).detach()
                            actual = getattr(getattr(restored, name), key).detach()
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0.51 / scale)

    def test_eight_head_forward_selects_the_loader_bucket(self):
        feature_set = features.get_feature_set_from_name('A')
        net = model.QuickStarter(feature_set, num_heads=8)
        with torch.no_grad():
            net.output.bias.copy_(torch.arange(8))
        indices = torch.tensor([7, 0, 5, 1, 6, 4, 3, 2, 11])
        zeros = torch.zeros(len(indices), model.QUICK_WIDTH)
        us = torch.ones(len(indices), 1)
        with patch.object(net.input, 'forward', return_value=(zeros, zeros)):
            scores = net(us, 1 - us, None, None, None, None, None, indices)
        torch.testing.assert_close(scores.flatten(), indices.clamp(max=7).float())

    def test_dual_activation_uses_both_weight_groups(self):
        feature_set = features.get_feature_set_from_name('A')
        net = model.QuickStarter(feature_set, activation='dual')
        with torch.no_grad():
            net.output.weight.zero_()
            net.output.bias.zero_()
            net.output.weight[0, 0] = 2
            net.output.weight[0, 2 * model.QUICK_WIDTH] = 3
        white = torch.full((1, model.QUICK_WIDTH), 0.25)
        black = torch.zeros_like(white)
        us = torch.ones(1, 1)
        with patch.object(net.input, 'forward', return_value=(white, black)):
            scores = net(us, 1 - us, None, None, None, None, None, None)
        torch.testing.assert_close(scores, torch.tensor([[0.875]]))
