# ERFNet Lane Detection (C++)

C++ version of `demo.py`, based on ONNX Runtime (CUDA) and OpenCV. Everything is built and executed in Docker.

### 1. Export the model

Run this in an environment with PyTorch and onnx. The batch size must be 1.

```Shell
python export_onnx.py --batch_size 1 \
    --encoder_path ckpts/220801_erfnet_encoder.pth \
    --est_decoder_path ckpts/220801_erfnet_est_decoder.pth \
    --seg_decoder_path ckpts/220801_erfnet_seg_decoder.pth \
    --onnx_path ckpts/220801_erfnet_b1.onnx
```

### 2. Build

Unit tests are executed during the build.

```Shell
docker build -t erfnet-lane-cpp cpp
```

### 3. Run

```Shell
docker run --rm --gpus all -u $(id -u):$(id -g) \
    -v $PWD/ckpts:/ckpts:ro -v <data directory>:/data:ro -v <output directory>:/output \
    erfnet-lane-cpp --model=/ckpts/220801_erfnet_b1.onnx --input=/data/<file> --output=/output --fit
```

| Option | Description |
|---|---|
| `--input` | `.bin` / `.dat` (raw 1920x1080 BGR frames, same as `demo.py`), `.txt` (image list) or an image |
| `--root` | directory prepended to the paths of an image list |
| `--threshold` | minimum lane probability (default 0.3) |
| `--fit` | fit a straight line to each lane, not suitable for curves |
| `--output` | directory to save overlay images |
| `--save_mask` | save lane maps (0: background, 1 ~ 4: L2, L1, R1, R2) instead of overlay images |
| `--show` | show overlay images in a window (needs access to a display) |
| `--cpu` | run on CPU |

Options with a value must be written as `--name=value`.

### Library

`erfnet::LaneDetector` in `include/lane_detector.h` takes a BGR frame and returns the lane map, the segmentation
probabilities and, when `fit` is enabled, the line of each lane. `erfnet::ToFrame` converts a line to the coordinates of
the original frame.
