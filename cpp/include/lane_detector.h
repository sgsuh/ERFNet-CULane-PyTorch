#pragma once

#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "lane_fit.h"
#include "marking.h"

namespace erfnet {

enum class Provider { kTensorrt, kCuda, kCpu };

struct DetectorConfig {
    std::string model_path;
    float threshold = 0.3f;  // Minimum lane probability
    bool fit = false;        // Fit a line to each lane, see FitParams
    bool marking = false;    // Find stop lines and crosswalks
    float stop_threshold = 0.35f;  // Minimum probability of stop lines, 1 selects only pixels where it is the maximum
    bool ego = false;        // Keep only stop lines and crosswalks on the path of the vehicle, needs marking
    float center = 0.5f;     // Column of the driving direction / width of the frame
    Provider provider = Provider::kTensorrt;

    // TensorRT only
    bool fp16 = true;
    std::string cache_dir;  // Engines are saved here, otherwise they are built at every start
    FitParams fit_params;
};

struct LaneResult {
    cv::Mat input;     // CV_8UC3 (960 x 270), lower half of the frame
    cv::Mat lane_map;  // CV_8UC1 (960 x 270), 0 is background and 1 ~ 4 are L2, L1, R1, R2
    cv::Mat seg_prob;  // CV_32FC4 (960 x 270), empty if the model is exported with --lane_only
    Lines lines;       // Only filled when fit is enabled, in the coordinates of lane_map

    // Only filled when marking is enabled, in the coordinates of lane_map
    cv::Mat marking_map;           // CV_8UC1 (960 x 270), values of Marking
    std::vector<Line> stop_lines;  // Near edge
    std::vector<Line> crosswalks;  // Polygon

    double preprocess_ms = 0.0;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
};

class LaneDetector {
public:
    explicit LaneDetector(const DetectorConfig& config);

    // frame: CV_8UC3 in BGR order
    LaneResult Detect(const cv::Mat& frame);

private:
    // lane_map and lane_prob are filled
    void RunFull(LaneResult& result, cv::Mat& lane_prob);
    void RunLaneOnly(LaneResult& result, cv::Mat& lane_prob);

    DetectorConfig config_;
    Ort::Env env_;
    Ort::Session session_{nullptr};
    bool lane_only_ = false;
    bool has_marking_ = false;
    std::vector<float> input_;
    std::vector<uint8_t> frame_input_;  // Input of the model exported with --lane_only
};

// Convert a line of lane_map to the coordinates of the original frame
Line ToFrame(const Line& line, const cv::Size& frame_size);

cv::Mat DrawOverlay(const LaneResult& result);

}  // namespace erfnet
