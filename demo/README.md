# DeepSight · Local face-crop classifier

This bilingual demo takes a cropped image of one face and returns the two softmax scores from the [ResNet-50 experiment](../experiment.ipynb). It expects a face crop as input. It cannot locate faces or establish whether an image is authentic. Unseen generators, edits and JPEG compression can all change the result.

## Start with a trained checkpoint

Use a fresh Python 3.11 or 3.12 environment. Run these commands from the repository root after training the notebook.

```bash
python -m pip install -r demo/requirements.txt
python demo/app.py
```

The app looks for `artifacts/synthetic-face-classification/best.pt` by default. Open `http://127.0.0.1:7860`, upload a crop you have permission to use, then choose **Analyze**. Gradio can temporarily cache uploads on the host. The app disables public sharing. Use `--image` for local command-line inference without starting the interface.

```bash
python demo/app.py --checkpoint path/to/best.pt --image path/to/crop.jpg
```

The JSON result contains `fake` and `real` scores. The notebook saves the output order in `classes`. Both interfaces use that exact order. CPU inference is the default. Add `--device cuda` when using a CUDA-enabled PyTorch installation and compatible GPU.

## Original V2 training checkpoint

For the original local V2 run, supply its training checkpoint explicitly. This file has `model_state_dict` and `architecture=ResNet50_Custom_FC`. It omits class names, so the option selects the known V2 folder order, `fake=0` and `real=1`. Use this mode only with that run.

```bash
python demo/app.py --original-v2 --checkpoint path/to/ai_facedetector_V2_Complete_Model_Checkpoint.pth
```

Use only trusted local checkpoints. The loader uses restricted tensor loading and requires an exact match with the network architecture. It rejects the older serialized full-model object. Trained weights and example photos are omitted from the repository.

## Input and output checks

The app converts images to RGB, resizes to 256 × 256, takes a 224 × 224 center crop and applies the notebook’s ImageNet normalization. The model runs in evaluation mode with gradients disabled. Missing checkpoints, ambiguous labels and non-finite outputs stop inference.

Run offline tests using generated pixel arrays and in-memory model parameters. These checks cover preprocessing, the classifier head, label order, V2 schema selection and error handling. They do not measure accuracy.

```bash
python -m unittest discover -s demo -v
```

A separate local check used the original V2 training checkpoint on nine example images. Each produced two finite scores summing to one. The local Gradio page loaded and the callback returned both bilingual labels. The examples lacked verified labels, so no accuracy is reported.

## Optional CPU container

Build from the `demo` directory context and mount a trusted notebook checkpoint read-only. Replace the example host path with the absolute path to your file. On Windows, use a path such as `C:/models/best.pt`.

```bash
docker build -t deepsight-face demo
docker run --rm -p 127.0.0.1:7860:7860 --mount "type=bind,source=/absolute/path/to/best.pt,target=/weights/model.pt,readonly" deepsight-face
```

For the original V2 training checkpoint, mount the V2 file at the same container path and append `--original-v2` to the command.
