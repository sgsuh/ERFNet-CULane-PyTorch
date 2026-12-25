#include "lane_detector.h"

#include <array>
#include <chrono>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace erfnet {
namespace {

constexpr int kWidth = 960;
constexpr int kHeight = 270;
constexpr int kInputHeight = 272;  // Two rows are padded, since the input must be a multiple of 8
constexpr int kEstClasses = kNumLanes + 1;
constexpr int kSegClasses = 4;

const std::array<const char*, 1> kInputNames = {"erfnet_input"};
const std::array<const char*, 2> kOutputNames = {"estimation", "segmentation"};

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void CheckShape(const std::vector<int64_t>& actual, const std::vector<int64_t>& expected, const std::string& name)
{
    if (actual != expected) {
        std::string message = "unexpected shape of " + name + ": [";

        for (int64_t dim : actual) {
            message += " " + std::to_string(dim);
        }

        throw std::runtime_error(message + " ], export the model with --batch_size 1");
    }
}

}  // namespace

LaneDetector::LaneDetector(const DetectorConfig& config)
    : config_(config), env_(ORT_LOGGING_LEVEL_WARNING, "erfnet"), input_(kInputHeight * kWidth * 3, 0.0f)
{
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    if (config_.use_cuda) {
        options.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
    }

    session_ = Ort::Session(env_, config_.model_path.c_str(), options);

    CheckShape(session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(),
               {1, kInputHeight, kWidth, 3}, kInputNames[0]);

    // The first inference is slow, so run it once in advance
    Detect(cv::Mat::zeros(kHeight * 2, kWidth, CV_8UC3));
}

LaneResult LaneDetector::Detect(const cv::Mat& frame)
{
    if (frame.empty() || frame.type() != CV_8UC3 || frame.rows < 2) {
        throw std::invalid_argument("frame must be a non-empty CV_8UC3 image");
    }

    LaneResult result;
    auto start = Clock::now();

    // Mean subtraction and softmax are included in the model
    cv::resize(frame.rowRange(frame.rows / 2, frame.rows), result.input, cv::Size(kWidth, kHeight));
    cv::Mat input(kHeight, kWidth, CV_32FC3, input_.data());  // Padded rows stay zero
    result.input.convertTo(input, CV_32FC3);
    result.preprocess_ms = ElapsedMs(start);

    start = Clock::now();
    const std::array<int64_t, 4> shape = {1, kInputHeight, kWidth, 3};
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const Ort::Value tensor =
        Ort::Value::CreateTensor<float>(memory, input_.data(), input_.size(), shape.data(), shape.size());
    std::vector<Ort::Value> outputs = session_.Run(Ort::RunOptions{nullptr}, kInputNames.data(), &tensor, 1,
                                                   kOutputNames.data(), kOutputNames.size());
    result.inference_ms = ElapsedMs(start);

    start = Clock::now();
    CheckShape(outputs[0].GetTensorTypeAndShapeInfo().GetShape(), {1, kHeight, kWidth, kEstClasses}, kOutputNames[0]);
    CheckShape(outputs[1].GetTensorTypeAndShapeInfo().GetShape(), {1, kHeight, kWidth, kSegClasses}, kOutputNames[1]);

    cv::Mat(kHeight, kWidth, CV_32FC(kSegClasses), outputs[1].GetTensorMutableData<float>()).copyTo(result.seg_prob);

    // Compare only lane probabilities (background is excluded)
    const float* est = outputs[0].GetTensorData<float>();
    cv::Mat lane_prob(kHeight, kWidth, CV_32FC1);
    result.lane_map.create(kHeight, kWidth, CV_8UC1);

    for (int y = 0; y < kHeight; ++y) {
        uchar* map_row = result.lane_map.ptr<uchar>(y);
        float* prob_row = lane_prob.ptr<float>(y);

        for (int x = 0; x < kWidth; ++x, est += kEstClasses) {
            int best = 1;

            for (int c = 2; c < kEstClasses; ++c) {
                if (est[c] > est[best]) {
                    best = c;
                }
            }

            prob_row[x] = est[best];
            map_row[x] = est[best] < config_.threshold ? 0 : static_cast<uchar>(best);
        }
    }

    if (config_.fit) {
        result.lines = FitLanes(result.lane_map, lane_prob, config_.fit_params);
        result.lane_map = DrawLines(result.lines, result.lane_map.size(), config_.fit_params.thickness);
    }

    result.postprocess_ms = ElapsedMs(start);

    return result;
}

Line ToFrame(const Line& line, const cv::Size& frame_size)
{
    const int offset = frame_size.height / 2;
    const double scale_x = static_cast<double>(frame_size.width) / kWidth;
    const double scale_y = static_cast<double>(frame_size.height - offset) / kHeight;
    const auto convert = [&](const cv::Point& p) {
        return cv::Point(cvRound((p.x + 0.5) * scale_x - 0.5), cvRound((p.y + 0.5) * scale_y - 0.5) + offset);
    };

    return {convert(line.top), convert(line.bottom)};
}

cv::Mat DrawOverlay(const LaneResult& result)
{
    // Same colors as demo.py (BGR)
    static const std::array<cv::Vec3b, kNumLanes + 1> colors = {
        cv::Vec3b(0, 0, 0), cv::Vec3b(255, 255, 0), cv::Vec3b(255, 0, 0), cv::Vec3b(0, 0, 255), cv::Vec3b(0, 255, 255)};
    cv::Mat output = result.input.clone();

    for (int y = 0; y < output.rows; ++y) {
        const uchar* map_row = result.lane_map.ptr<uchar>(y);
        cv::Vec3b* out_row = output.ptr<cv::Vec3b>(y);

        for (int x = 0; x < output.cols; ++x) {
            if (map_row[x] != 0) {
                out_row[x] = colors[map_row[x]];
            }
        }
    }

    return output;
}

}  // namespace erfnet
