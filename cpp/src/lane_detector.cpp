#include "lane_detector.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace erfnet {
namespace {

constexpr int kWidth = 960;
constexpr int kHeight = 270;
constexpr int kInputHeight = 272;  // Two rows are padded, since the input must be a multiple of 8
constexpr int kEstClasses = kNumLanes + 1;
constexpr int kSegClasses = 4;

const std::array<const char*, 1> kInputNames = {"erfnet_input"};
const std::vector<const char*> kOutputNames = {"estimation", "segmentation"};
const std::array<const char*, 1> kLaneOnlyInputNames = {"frame"};
const std::vector<const char*> kLaneOnlyOutputNames = {"lane_prob", "lane_index"};
const std::vector<const char*> kMarkingOutputNames = {"lane_prob", "lane_index", "marking", "stop_line_prob"};
const std::array<int64_t, 4> kInputShape = {1, kInputHeight, kWidth, 3};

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

template <typename T>
std::vector<Ort::Value> Infer(Ort::Session& session, std::vector<T>& input,
                              const std::array<const char*, 1>& input_names,
                              const std::vector<const char*>& output_names)
{
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const Ort::Value tensor =
        Ort::Value::CreateTensor<T>(memory, input.data(), input.size(), kInputShape.data(), kInputShape.size());

    return session.Run(Ort::RunOptions{nullptr}, input_names.data(), &tensor, 1, output_names.data(),
                       output_names.size());
}

// Cached engines contain weights but ONNX Runtime does not check them, so a directory is made for each model
std::string GetEngineDirectory(const std::string& cache_dir, const std::string& model_path)
{
    std::ifstream file(model_path, std::ios::binary);

    if (!file) {
        throw std::runtime_error("cannot open " + model_path);
    }

    uint64_t hash = 14695981039346656037ULL;  // FNV-1a
    std::vector<char> buffer(1 << 20);

    while (file.read(buffer.data(), static_cast<std::streamsize>(buffer.size())), file.gcount() > 0) {
        for (std::streamsize i = 0; i < file.gcount(); ++i) {
            hash = (hash ^ static_cast<unsigned char>(buffer[i])) * 1099511628211ULL;
        }
    }

    char name[17];
    std::snprintf(name, sizeof(name), "%016llx", static_cast<unsigned long long>(hash));
    const std::filesystem::path path = std::filesystem::path(cache_dir) / name;
    std::filesystem::create_directories(path);

    return path.string();
}

void AppendTensorrt(Ort::SessionOptions& options, const DetectorConfig& config)
{
    std::vector<std::pair<std::string, std::string>> items = {{"trt_fp16_enable", config.fp16 ? "1" : "0"}};

    if (!config.cache_dir.empty()) {
        items.emplace_back("trt_engine_cache_enable", "1");
        items.emplace_back("trt_engine_cache_path", GetEngineDirectory(config.cache_dir, config.model_path));
    }

    std::vector<const char*> keys, values;

    for (const auto& item : items) {
        keys.push_back(item.first.c_str());
        values.push_back(item.second.c_str());
    }

    const OrtApi& api = Ort::GetApi();
    OrtTensorRTProviderOptionsV2* raw = nullptr;
    Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&raw));
    const std::unique_ptr<OrtTensorRTProviderOptionsV2, decltype(api.ReleaseTensorRTProviderOptions)> trt_options(
        raw, api.ReleaseTensorRTProviderOptions);
    Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(raw, keys.data(), values.data(), keys.size()));
    options.AppendExecutionProvider_TensorRT_V2(*raw);
}

}  // namespace

LaneDetector::LaneDetector(const DetectorConfig& config) : config_(config), env_(ORT_LOGGING_LEVEL_ERROR, "erfnet")
{
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    if (config_.provider == Provider::kTensorrt) {
        AppendTensorrt(options, config_);
    }

    if (config_.provider != Provider::kCpu) {
        options.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
    }

    session_ = Ort::Session(env_, config_.model_path.c_str(), options);

    Ort::AllocatorWithDefaultOptions allocator;
    lane_only_ = std::string(session_.GetInputNameAllocated(0, allocator).get()) == kLaneOnlyInputNames[0];
    CheckShape(session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape(),
               {kInputShape.begin(), kInputShape.end()}, "input");
    has_marking_ = !lane_only_ || session_.GetOutputCount() == kMarkingOutputNames.size();

    if (config_.ego && !config_.marking) {
        throw std::invalid_argument("ego needs marking");
    }

    if (config_.marking && !has_marking_) {
        throw std::runtime_error("the model has no marking and stop_line_prob outputs, export it again with --marking");
    }

    // Padded rows stay zero
    if (lane_only_) {
        frame_input_.assign(kInputHeight * kWidth * 3, 0);
    }
    else {
        input_.assign(kInputHeight * kWidth * 3, 0.0f);
    }

    // The first inference is slow, so run it once in advance
    Detect(cv::Mat::zeros(kHeight * 2, kWidth, CV_8UC3));
}

LaneResult LaneDetector::Detect(const cv::Mat& frame)
{
    if (frame.empty() || frame.type() != CV_8UC3 || frame.rows < 2) {
        throw std::invalid_argument("frame must be a non-empty CV_8UC3 image");
    }

    LaneResult result;
    cv::Mat lane_prob;
    const auto start = Clock::now();

    // Mean subtraction and softmax are included in the model
    cv::resize(frame.rowRange(frame.rows / 2, frame.rows), result.input, cv::Size(kWidth, kHeight));
    result.preprocess_ms = ElapsedMs(start);

    if (lane_only_) {
        RunLaneOnly(result, lane_prob);
    }
    else {
        RunFull(result, lane_prob);
    }

    const auto fit_start = Clock::now();

    if (config_.fit) {
        result.lines = FitLanes(result.lane_map, lane_prob, config_.fit_params);
        result.lane_map = DrawLines(result.lines, result.lane_map.size(), config_.fit_params.thickness);
    }

    if (config_.marking) {
        result.stop_lines = FindStopLines(result.marking_map);
        result.crosswalks = FindCrosswalks(result.marking_map);

        if (config_.ego) {
            const auto is_other = [&](const Line& line) { return !IsOnPath(line, config_.center * kWidth); };

            for (std::vector<Line>* lines : {&result.stop_lines, &result.crosswalks}) {
                lines->erase(std::remove_if(lines->begin(), lines->end(), is_other), lines->end());
            }
        }
    }

    result.postprocess_ms += ElapsedMs(fit_start);

    return result;
}

void LaneDetector::RunFull(LaneResult& result, cv::Mat& lane_prob)
{
    auto start = Clock::now();
    cv::Mat input(kHeight, kWidth, CV_32FC3, input_.data());
    result.input.convertTo(input, CV_32FC3);
    result.preprocess_ms += ElapsedMs(start);

    start = Clock::now();
    const std::vector<Ort::Value> outputs = Infer(session_, input_, kInputNames, kOutputNames);
    result.inference_ms = ElapsedMs(start);

    start = Clock::now();
    CheckShape(outputs[0].GetTensorTypeAndShapeInfo().GetShape(), {1, kHeight, kWidth, kEstClasses}, kOutputNames[0]);
    CheckShape(outputs[1].GetTensorTypeAndShapeInfo().GetShape(), {1, kHeight, kWidth, kSegClasses}, kOutputNames[1]);

    result.seg_prob.create(kHeight, kWidth, CV_32FC(kSegClasses));
    std::copy_n(outputs[1].GetTensorData<float>(), kHeight * kWidth * kSegClasses, result.seg_prob.ptr<float>());

    if (config_.marking) {
        const float* seg = outputs[1].GetTensorData<float>();
        result.marking_map.create(kHeight, kWidth, CV_8UC1);
        uchar* marking = result.marking_map.ptr<uchar>();

        for (int i = 0; i < kHeight * kWidth; ++i, seg += kSegClasses) {
            const float stop_line = seg[kMarkingStopLine];
            marking[i] = stop_line >= config_.stop_threshold && stop_line >= seg[kMarkingCrosswalk]
                             ? static_cast<uchar>(kMarkingStopLine)
                             : static_cast<uchar>(std::max_element(seg, seg + kSegClasses) - seg);
        }
    }

    // Compare only lane probabilities (background is excluded)
    const float* est = outputs[0].GetTensorData<float>();
    lane_prob.create(kHeight, kWidth, CV_32FC1);
    result.lane_map.create(kHeight, kWidth, CV_8UC1);
    float* prob = lane_prob.ptr<float>();
    uchar* map = result.lane_map.ptr<uchar>();

    for (int i = 0; i < kHeight * kWidth; ++i, est += kEstClasses) {
        int best = 1;

        for (int c = 2; c < kEstClasses; ++c) {
            if (est[c] > est[best]) {
                best = c;
            }
        }

        prob[i] = est[best];
        map[i] = est[best] < config_.threshold ? 0 : static_cast<uchar>(best);
    }

    result.postprocess_ms = ElapsedMs(start);
}

void LaneDetector::RunLaneOnly(LaneResult& result, cv::Mat& lane_prob)
{
    auto start = Clock::now();
    result.input.copyTo(cv::Mat(kHeight, kWidth, CV_8UC3, frame_input_.data()));
    result.preprocess_ms += ElapsedMs(start);

    const std::vector<const char*>& output_names = has_marking_ ? kMarkingOutputNames : kLaneOnlyOutputNames;
    start = Clock::now();
    const std::vector<Ort::Value> outputs = Infer(session_, frame_input_, kLaneOnlyInputNames, output_names);
    result.inference_ms = ElapsedMs(start);

    start = Clock::now();

    for (size_t i = 0; i < outputs.size(); ++i) {
        CheckShape(outputs[i].GetTensorTypeAndShapeInfo().GetShape(), {1, kHeight, kWidth}, output_names[i]);
    }

    if (config_.marking) {
        result.marking_map.create(kHeight, kWidth, CV_8UC1);
        const uint8_t* src_marking = outputs[2].GetTensorData<uint8_t>();
        const float* src_stop_line = outputs[3].GetTensorData<float>();
        uchar* marking = result.marking_map.ptr<uchar>();

        for (int i = 0; i < kHeight * kWidth; ++i) {
            marking[i] = src_stop_line[i] >= config_.stop_threshold ? static_cast<uchar>(kMarkingStopLine) : src_marking[i];
        }
    }

    const float* src_prob = outputs[0].GetTensorData<float>();
    const uint8_t* src_index = outputs[1].GetTensorData<uint8_t>();
    lane_prob.create(kHeight, kWidth, CV_32FC1);
    result.lane_map.create(kHeight, kWidth, CV_8UC1);
    float* prob = lane_prob.ptr<float>();
    uchar* map = result.lane_map.ptr<uchar>();

    for (int i = 0; i < kHeight * kWidth; ++i) {
        prob[i] = src_prob[i];
        map[i] = src_prob[i] < config_.threshold ? 0 : static_cast<uchar>(src_index[i] + 1);
    }

    result.postprocess_ms = ElapsedMs(start);
}

Line ToFrame(const Line& line, const cv::Size& frame_size)
{
    const int offset = frame_size.height / 2;
    const double scale_x = static_cast<double>(frame_size.width) / kWidth;
    const double scale_y = static_cast<double>(frame_size.height - offset) / kHeight;
    const auto convert = [&](const cv::Point& p) {
        return cv::Point(cvRound((p.x + 0.5) * scale_x - 0.5), cvRound((p.y + 0.5) * scale_y - 0.5) + offset);
    };

    Line output;

    for (const cv::Point& p : line) {
        output.push_back(convert(p));
    }

    return output;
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

    for (const Line& crosswalk : result.crosswalks) {
        cv::polylines(output, crosswalk, true, cv::Scalar(255, 0, 255), 2);
    }

    for (const Line& stop_line : result.stop_lines) {
        cv::polylines(output, stop_line, false, cv::Scalar(0, 255, 0), 3);
    }

    return output;
}

}  // namespace erfnet
