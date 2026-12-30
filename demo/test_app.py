"""Offline tests with synthetic pixels. No trained weights or photos required."""

from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch
from torch import nn

import app


class DemoTests(unittest.TestCase):
    def test_label_order_and_rgb_conversion(self):
        model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))
        with torch.no_grad():
            model[-1].weight.zero_()
            model[-1].bias.copy_(torch.tensor([1.0, -1.0]))
        record = {'classes': ['real', 'fake'], 'state_dict': model.state_dict()}
        _, names = app.unpack_checkpoint(record)
        scores = app.predict(Image.new('L', (241, 377)), model.eval(), names)
        self.assertGreater(scores['real'], scores['fake'])
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=6)

    def test_validation_transform(self):
        image = Image.new('RGB', (316, 580), 'white')
        values = app.PREPROCESS(image)
        self.assertEqual(tuple(values.shape), (3, 224, 224))
        for channel, mean, std in zip(values, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)):
            self.assertAlmostEqual(channel[0, 0].item(), (1 - mean) / std, places=5)

    def test_explicit_original_format(self):
        record = {'architecture': 'ResNet50_Custom_FC', 'model_state_dict': {'w': torch.ones(1)}}
        with self.assertRaises(ValueError):
            app.unpack_checkpoint(record)
        state, names = app.unpack_checkpoint(record, original_v2=True)
        self.assertIs(state, record['model_state_dict'])
        self.assertEqual(names, ('fake', 'real'))

    def test_missing_or_ambiguous_input(self):
        for labels in ([], ['real', 'real'], ['dog', 'cat'], None):
            with self.assertRaises(ValueError):
                app.unpack_checkpoint({'classes': labels, 'state_dict': {'w': torch.ones(1)}})
        with self.assertRaises(ValueError):
            app.predict(None, None, ())
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            app.load_classifier(Path(tmp) / 'missing.pt', 'cpu')

    def test_invalid_outputs(self):
        model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))
        with torch.no_grad():
            model[-1].bias.fill_(float('nan'))
        with self.assertRaises(ValueError):
            app.predict(Image.new('RGB', (232, 293)), model.eval(), ('fake', 'real'))

    def test_head(self):
        model = app.build_model()
        layers = [m for m in model.fc if isinstance(m, nn.Linear)]
        self.assertEqual([(m.in_features, m.out_features) for m in layers],
                         [(2048, 512), (512, 128), (128, 2)])


if __name__ == '__main__':
    unittest.main()
