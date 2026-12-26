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

To find stop lines and crosswalks, use `--marking` instead of `--lane_only`.

Models exported with `--marking` by an older version must be exported again.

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
Engines with `fp16` are not exactly the same after each build, so lanes can move slightly (about 1 pixel on average).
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
| `--marking` | find stop lines and crosswalks, the model must be exported with `--marking` or without `--lane_only` |
| `--stop_threshold` | minimum probability of stop lines (default 0.35), see below |
| `--ego` | keep only stop lines and crosswalks on the path of the vehicle, needs `--marking` |
| `--camera` | camera calibration file to calculate distances, see [camera_example.cfg](camera_example.cfg) |
| `--auto_pitch` | replace `pitch` of the camera file with the one estimated from lanes, see below |
| `--result` | file to save lanes, stop lines and crosswalks, needs `--fit` or `--curve` |
| `--provider` | `tensorrt` (default), `cuda` or `cpu` |
| `--precision` | `fp16` (default) or `fp32`, TensorRT only |
| `--cache` | directory to save TensorRT engines |

Options with a value must be written as `--name=value`.

### Stop lines, crosswalks and distances

```Shell
docker run --rm --gpus all -u $(id -u):$(id -g) \
    -v $PWD/ckpts:/ckpts -v <data directory>:/data:ro -v <output directory>:/output \
    erfnet-lane-cpp --model=/ckpts/220801_erfnet_marking_b1.onnx --cache=/ckpts/trt_cache \
    --input=/data/<file> --curve --marking --camera=/data/<camera file> --output=/output --result=/output/result.jsonl
```

`--result` writes a JSON object per frame.

```
{"frame": 0,
 "lanes": [{"id": 2, "points": [[x, y], ...], "ground": [[forward, left], ...]}, ...],
 "pitch": 0.35,
 "stop_lines": [{"distance": 12.30, "points": [[x, y], [x, y]], "ground": [...]}, ...],
 "crosswalks": [{"distance": 15.10, "points": [[x, y], ...], "ground": [...]}, ...]}
```

- `points` are pixels of the original frame. A stop line is its near edge and a crosswalk is a polygon.
- `ground`, `distance` and `pitch` (used for the distances of the frame) are only written with `--camera`. They are meters **from the camera**, not from the bumper.
  Points above the horizon or farther than 100 m are `null`.
- `distance` of a stop line is measured at the part closest to the driving direction. For a crosswalk it is the nearest
  edge ahead of the vehicle, or the nearest edge if the crosswalk is not ahead.
- Stop lines and crosswalks of other lanes and roads are also reported. Add `--ego` to keep only those on the path of
  the vehicle.
- Lower `--stop_threshold` to find more stop lines. On 1000 validation images of the segmentation dataset, for stop lines
  on the path of the vehicle:

  | `--stop_threshold` | Found | Wrong |
  |---|---|---|
  | 1 (only the most probable class) | 88% (150 / 171) | 6 |
  | 0.35 | 91% (155 / 171) | 7 |
  | 0.25 | 94% (161 / 171) | 13 |

- `--ego` assumes that the vehicle goes straight ahead and the camera faces forward: the path is the center column of
  the image, or `cx` of the camera file. Detected lanes are not used because they are often missing or wrong at
  intersections. It can be wrong far ahead on curves, when turning, or when a vehicle ahead hides the marking.
- The road is assumed to be flat, so distances are wrong on slopes. `camera_height` must be measured from the ground:
  an error of 10% makes all distances wrong by 10%.
- If `pitch` is unknown, set it to 0 and add `--auto_pitch`. The pitch is estimated from the crossing points of straight
  lanes, and the median of all frames replaces `pitch` after 300 frames with straight lanes. Until then distances are
  calculated with the camera file. The estimated pitch is also printed at the end without `--auto_pitch`: write it to the
  camera file to have correct distances from the first frame.
  - Drive several minutes on different roads. On 60 validation segments of OpenLane joined in random order, the error
    was 0.08 degrees (median) and 0.34 degrees (worst) after 300 frames, 0.05 and 0.17 degrees after 2000 frames. An
    error of 1 degree makes a distance of 25 m wrong by 8 m if the camera is 2.4 m high, and more if it is lower.
  - The camera must face forward within 3 degrees. It is the pitch of the camera on the vehicle: slopes and braking are
    not followed, and a long slope or a long stop shifts the median.

### Library

`erfnet::LaneDetector` in `include/lane_detector.h` takes a BGR frame and returns the lane map and, when `fit` is
enabled, the line of each lane as points from top to bottom. `erfnet::ToFrame` converts a line to the coordinates of
the original frame. `erfnet::GroundProjector` in `include/camera.h` converts points of the frame to the ground.
