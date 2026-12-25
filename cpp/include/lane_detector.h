#pragma once

#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "lane_fit.h"

namespace erfnet {

struct DetectorConfig {
    std::string model_path;
    float threshold = 0.3f;  // Minimum lane probability
    bool fit = false;        // Fit a straight line to each lane
    bool use_cuda = true;
    FitParams fit_params;
};

struct LaneResult {
    cv::Mat input;     // CV_8UC3 (960 x 270), lower half of the frame
    cv::Mat lane_map;  // CV_8UC1 (960 x 270), 0 is background and 1 ~ 4 are L2, L1, R1, R2
    cv::Mat seg_prob;  // CV_32FC4 (960 x 270), softmax output of the segmentation decoder
    Lines lines;       // Only filled when fit is enabled, in the coordinates of lane_map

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
    DetectorConfig config_;
    Ort::Env env_;
    Ort::Session session_{nullptr};
    std::vector<float> input_;
};

// Convert a line of lane_map to the coordinates of the original frame
Line ToFrame(const Line& line, const cv::Size& frame_size);

cv::Mat DrawOverlay(const LaneResult& result);

}  // namespace erfnet
