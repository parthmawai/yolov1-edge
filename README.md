# YOLOv1 in PyTorch and object detection on Snapdragon X Elite

This repository explores two questions. How does a YOLOv1-style model learn which box is responsible for an object? How can you tell whether a quantized vision graph actually ran on a Snapdragon NPU?

The experiments use **two different models**.

| | PyTorch training experiment | ONNX inference experiment |
| --- | --- | --- |
| Input | RGB, 448 × 448 | RGB, 640 × 640 |
| Model | 24 convolutional layers and two dense layers | Separate quantized detector with 64 convolution nodes |
| Output | 7 × 7 grid, 20 class scores and two boxes per cell | 8,400 candidate boxes, scores and class IDs |
| Evidence | Data loading, forward pass, loss and gradient tests | CPU and QNN execution profiles and timing samples |

## Measured inference latency

On a Snapdragon X Elite X1E-78-100 laptop, the median time for a single ONNX Runtime inference was **13.25 ms on QNN HTP** and **232.48 ms on the two-thread CPU configuration**.

| Backend | Median | 95th percentile | Samples |
| --- | ---: | ---: | --- |
| CPU, two intra-op threads | 232.479 ms | 250.249 ms | [50 timings](measurements/cpu.json) |
| Qualcomm QNN, HTP backend | 13.247 ms | 14.712 ms | [50 timings](measurements/htp.json) |

These figures describe the separate 640-pixel detector. Both sessions used the same all-zero tensor and model hash, five warm-up runs and 50 timed calls to `session.run` with profiling enabled. They exclude model loading, image capture, preprocessing, drawing and suppression of overlapping boxes. The experiment measures latency only. It does not establish accuracy, output equivalence, live FPS, power use or speed on a phone.

The [runner](npu_inference.py) requests the HTP backend explicitly, disables CPU fallback in HTP mode and checks the providers of executed nodes in the runtime profile. It rejects mixed or missing evidence. The measurements include the SHA-256 of the local model. Its origin and redistribution terms are unverified, so the binary is excluded. Exact reproduction requires the same file.

## Run the tests without weights or a dataset

Use Python 3.12 in a fresh environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The 14 tests cover cell assignment, box units, gradients, empty targets, calibration arrays, graph compatibility, execution-provider checks, timing summaries, preprocessing and detection overlays. Shape tests use PyTorch's meta device to avoid allocating the full model. The loss tests compute gradients on CPU.

## Experiment 1 — Train a grid detector

The [model](yolov1_scratch_model.py) uses ReLU6 activations. The [dataset](yolov1_scratch_dataset.py) maps the first object centered in each cell to a training target. The [loss](yolov1_scratch_loss.py) compares each predictor with the target using intersection over union. Cell-relative center offsets and image-relative sizes are converted to the same units before comparison. Only the responsible predictor receives the localization loss. This variant uses binary objectness and a signed square-root transform for box sizes.

Supply your own Pascal VOC 2007 images and converted labels. Each label row contains a zero-based class ID followed by normalized center x, center y, width and height, separated by spaces. Raw VOC XML needs conversion before training.

```text
data/train.csv                                      # header: image,label
data/VOCdevkit/VOC2007/JPEGImages/000005.jpg
data/VOCdevkit/VOC2007/labels/000005.txt
```

A matching CSV row is `000005.jpg,000005.txt`. Use the following command to run a single optimizer step and write a checkpoint on a machine with sufficient memory.

```bash
python yolov1_scratch_train.py --batch-size 1 --epochs 1 --max-steps 1 --output trial.pth
```

The default network has 271,703,550 parameters. Float32 weights alone take about 1 GiB. Gradients, activations and Adam states require several more GiB. The local verification used one VOC sample with random weights and produced a finite loss and a 1 × 7 × 7 × 30 output. No trained accuracy is claimed.

[Calibration reader](data_reader.py) is a standalone utility for already exported NCHW graphs. It requires an explicit input name and resolution. It does not turn the training checkpoint into the detector below.

## Experiment 2 — Profile a compatible ONNX detector

The reference measurements used Python 3.12, Windows build 26300 and ONNX Runtime QNN 1.22.0. To run the CPU path, use the test environment above. For HTP, use a separate compatible Windows environment with `requirements-qnn.txt` and [the Qualcomm QNN runtime](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html). Keep the plain and QNN distributions in different environments.

```bash
python npu_inference.py --model detector.onnx --backend cpu --output my-cpu.json
python npu_inference.py --model detector.onnx --backend htp --output my-htp.json
```

Output files must be new. If necessary, specify the trusted HTP library with `--htp-library`. The runner expects float32 input `image` of shape [1,3,640,640] and the following named outputs.

| Name | Shape | Expected meaning for the preview |
| --- | --- | --- |
| `boxes` | [1,8400,4] | Decoded XYXY in 640-pixel coordinates |
| `scores` | [1,8400] | Class confidence |
| `class_ids` | [1,8400] | Zero-based IDs assuming COCO-80 order |

Only `--camera` opens a camera. Press Q or Escape to exit. The [preview](vision.py) stretches BGR frames into square RGB tensors, filters by score, suppresses overlapping boxes within each class and displays measured inference time. Camera operation and the model's label ordering were not verified. There is no estimated hardware utilization gauge.
