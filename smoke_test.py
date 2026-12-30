"""Run one CPU epoch and compare the notebook and demo on the same input."""
from contextlib import chdir
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import nbformat
from PIL import Image
import torch

from demo import app

matplotlib.use('Agg')


def main():
    torch.set_num_threads(1)
    notebook = nbformat.read(Path(__file__).with_name('experiment.ipynb'), as_version=4)
    nbformat.validate(notebook)
    with TemporaryDirectory() as scratch, chdir(scratch):
        data = Path('data/real_vs_fake/real-vs-fake')
        labels = ['fake', 'real']
        for index, split in enumerate(('train', 'valid', 'test')):
            for name, color in zip(labels, (48, 192)):
                folder = data / split / name
                folder.mkdir(parents=True)
                for i in range(2):
                    pixels = (color, 80 * index, 100 * i)
                    Image.new('RGB', (80, 64), pixels).save(folder / f'{i}.png')

        scope = {}
        for cell in notebook.cells:
            if cell.cell_type != 'code':
                continue
            exec(compile(cell.source, cell.id, 'exec'), scope)
            if cell.id == 'step-03':
                scope.update(EPOCHS=1, BATCH_SIZE=2, PRETRAINED=False, device=torch.device('cpu'))
                scope['tqdm'] = lambda iterator, **kwargs: iterator
            elif cell.id == 'step-07':
                train, valid, test = (scope['splits'][key] for key in ('train', 'val', 'test'))
                assert train.transform is scope['train_transform']
                assert valid.transform is test.transform is scope['eval_transform']
                paths = {path for split in (train, valid, test) for path, _ in split.samples}
                assert len(paths) == 12

        out = scope['OUT']
        history = json.loads((out / 'history.json').read_text())
        metrics = json.loads((out / 'metrics.json').read_text())
        assert metrics['best_epoch'] == len(history) == 1
        assert all(math.isfinite(v) for v in history[0].values())
        assert math.isfinite(metrics['test_loss'])
        with (out / 'confusion.csv').open(encoding='utf-8', newline='') as stream:
            header, *rows = csv.reader(stream)
        assert header[1:] == [row[0] for row in rows] == labels
        matrix = [list(map(int, row[1:])) for row in rows]
        assert sum(map(sum, matrix)) == metrics['test_images'] == len(test)
        assert sum(row[i] for i, row in enumerate(matrix)) / len(test) == metrics['test_accuracy']

        model, classes = app.load_classifier(out / 'best.pt', 'cpu')
        assert list(classes) == labels
        with Image.open(test.samples[0][0]) as image, torch.inference_mode():
            expected = scope['model'](test.transform(image)[None])[0].softmax(dim=0)
            scores = app.predict(image, model, classes)
        torch.testing.assert_close(torch.tensor([scores[name] for name in labels]), expected)
        scope['plt'].close('all')
        print('PASS: training, split isolation, checkpoint, exports and demo inference')


if __name__ == '__main__':
    main()
