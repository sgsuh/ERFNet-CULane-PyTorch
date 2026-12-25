# ERFNet Lane Detection (C++)

C++ version of `demo.py`, based on ONNX Runtime (TensorRT / CUDA) and OpenCV. Everything is built and executed in Docker.

### 1. Export the model

Run this in an environment with PyTorch and onnx. The batch size must be 1.

```Shell
python export_onnx.py --batch_size 1 --lane_only \
    --encoder_path ckpts/220801_erfnet_encoder.pth \
    --est_decoder_path ckpts/220801_erfnet_est_decoder.pth \
    --seg_decoder_path ckpts/220801_erfnet_seg_decoder.pth \
    --onnx_path ckpts/220801_erfnet_lane_b1.onnx
```

`--lane_only` removes the segmentation decoder and selects the lane of each pixel on the GPU, which is much faster.
Without it, the segmentation probabilities are also available in `LaneResult`.

### 2. Build

Unit tests are executed during the build.

```Shell
docker build -t erfnet-lane-cpp cpp
```

### 3. Run

```Shell
docker run --rm --gpus all -u $(id -u):$(id -g) \
    -v $PWD/ckpts:/ckpts -v <data directory>:/data:ro -v <output directory>:/output \
    erfnet-lane-cpp --model=/ckpts/220801_erfnet_lane_b1.onnx --cache=/ckpts/trt_cache \
    --input=/data/<file> --output=/output --fit
```

The first start takes about 20 seconds to build the TensorRT engine. It is saved in `--cache` and reused after that.
Remove the cache directory when the versions in `Dockerfile` are changed.

| Option | Description |
|---|---|
| `--input` | `.bin` / `.dat` (raw 1920x1080 BGR frames, same as `demo.py`), `.txt` (image list) or an image |
| `--root` | directory prepended to the paths of an image list |
| `--threshold` | minimum lane probability (default 0.3) |
| `--fit` | fit a straight line to each lane, not suitable for curves |
| `--curve` | same as `--fit`, but fit a curve to clearly bent lanes |
| `--output` | directory to save overlay images |
| `--save_mask` | save lane maps (0: background, 1 ~ 4: L2, L1, R1, R2) instead of overlay images |
| `--show` | show overlay images in a window (needs access to a display) |
| `--provider` | `tensorrt` (default), `cuda` or `cpu` |
| `--precision` | `fp16` (default) or `fp32`, TensorRT only |
| `--cache` | directory to save TensorRT engines |

Options with a value must be written as `--name=value`.

### Library

`erfnet::LaneDetector` in `include/lane_detector.h` takes a BGR frame and returns the lane map and, when `fit` is
enabled, the line of each lane as points from top to bottom. `erfnet::ToFrame` converts a line to the coordinates of
the original frame.
