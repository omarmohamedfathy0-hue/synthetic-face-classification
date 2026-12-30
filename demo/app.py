"""Run the face-crop classifier locally, from the terminal or with Gradio."""

import argparse
import json
import os
from pathlib import Path
import pickle

from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms


DEFAULT_MODEL = (Path(__file__).resolve().parents[1] / 'artifacts'
                 / 'synthetic-face-classification' / 'best.pt')
DISPLAY = {'fake': 'Generated · مولّدة', 'real': 'Real · حقيقية'}
PREPROCESS = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def build_model():
    """Match the notebook's head. The checkpoint supplies all backbone weights."""
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 512), nn.BatchNorm1d(512),
        nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, 128),
        nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 2),
    )
    return model


def unpack_checkpoint(data, original_v2=False):
    if not isinstance(data, dict):
        raise ValueError('Expected a checkpoint dictionary.')
    if original_v2:
        if data.get('architecture') != 'ResNet50_Custom_FC':
            raise ValueError('Expected the original V2 ResNet50_Custom_FC checkpoint.')
        state = data.get('model_state_dict')
        # That exact training run used ImageFolder with fake=0, real=1.
        classes = ('fake', 'real')
    else:
        state = data.get('state_dict')
        classes = data.get('classes')
        if (not isinstance(classes, (list, tuple)) or len(classes) != 2
                or not all(isinstance(c, str) for c in classes)
                or set(classes) != set(DISPLAY)):
            raise ValueError('Expected a notebook checkpoint with fake and real labels. '
                             'For the original V2 training checkpoint, pass --original-v2.')
    if not isinstance(state, dict) or not state:
        raise ValueError('Missing model state dictionary.')
    return state, tuple(classes)


def load_classifier(path, device, original_v2=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'No checkpoint at {path}. Train the notebook or pass --checkpoint.')
    data = torch.load(path, map_location='cpu', weights_only=True)
    state, classes = unpack_checkpoint(data, original_v2)
    model = build_model()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), classes


@torch.inference_mode()
def predict(image, model, classes):
    if not isinstance(image, Image.Image):
        raise ValueError('Choose a face crop first. ارفع صورة وجه أولًا')
    device = next(model.parameters()).device
    batch = PREPROCESS(image.convert('RGB')).unsqueeze(0).to(device)
    logits = model(batch)
    if logits.shape != (1, 2) or not torch.isfinite(logits).all():
        raise ValueError('Expected two finite scores. Check the supplied weights.')
    scores = logits.softmax(dim=1)[0].tolist()
    return dict(zip(classes, scores, strict=True))


def build_ui(model, classes):
    os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
    import gradio as gr

    def classify(image):
        try:
            return {DISPLAY[k]: v for k, v in predict(image, model, classes).items()}
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    with gr.Blocks(title='DeepSight | Face crops', analytics_enabled=False) as demo:
        gr.Markdown('# DeepSight · تحليل صور الوجوه')
        gr.Markdown('Upload a tightly cropped face. Scores reflect patterns learned from the '
                    'training data and cannot establish authenticity.\n\n'
                    'ارفع صورة مقصوصة حول وجه واحد. النتائج تقديرات من النموذج ولا تثبت أصالة الصورة.')
        with gr.Row():
            face = gr.Image(type='pil', sources=['upload'], label='Face crop · صورة الوجه')
            result = gr.Label(num_top_classes=2, label='Model scores · تقديرات النموذج')
        with gr.Row():
            run = gr.Button('Analyze · تحليل', variant='primary')
            gr.ClearButton([face, result], value='Clear · مسح')
        face.change(lambda: None, outputs=result, queue=False)
        run.click(classify, inputs=face, outputs=result)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--original-v2', action='store_true',
                        help='Use only for the original V2 training checkpoint (fake=0, real=1).')
    parser.add_argument('--image', type=Path, help='Print scores as JSON instead of starting Gradio.')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Use --device cpu.')
    try:
        model, classes = load_classifier(args.checkpoint, args.device, args.original_v2)
        if args.image:
            with Image.open(args.image) as image:
                print(json.dumps(predict(image, model, classes)))
            return
    except pickle.UnpicklingError:
        parser.error('Restricted loading failed. Use best.pt or the V2 training checkpoint. '
                     'Serialized Python model objects are unsupported.')
    except (OSError, EOFError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    build_ui(model, classes).launch(share=False, server_port=7860,
                                    server_name=os.getenv('GRADIO_SERVER_NAME', '127.0.0.1'))


if __name__ == '__main__':
    main()
