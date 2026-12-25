#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "lane_detector.h"

namespace fs = std::filesystem;

namespace {

const char* kKeys =
    "{help h      |      | show this message }"
    "{model       |      | onnx file exported with --batch_size 1, --lane_only is faster }"
    "{input       |      | .bin (raw 1920x1080 BGR frames), .txt (image list) or an image }"
    "{root        |      | directory prepended to the paths of an image list }"
    "{threshold   | 0.3  | minimum lane probability }"
    "{fit         |      | fit a straight line to each lane (not suitable for curves) }"
    "{curve       |      | same as --fit, but fit a curve to clearly bent lanes }"
    "{provider    | tensorrt | tensorrt, cuda or cpu }"
    "{precision   | fp16 | fp16 or fp32, tensorrt only }"
    "{cache       |      | directory to save tensorrt engines, which take long to build }"
    "{output      |      | directory to save overlay images }"
    "{save_mask   |      | save lane maps (0 ~ 4) instead of overlay images }"
    "{show        |      | show overlay images in a window }";

class FrameSource {
public:
    virtual ~FrameSource() = default;
    virtual bool Read(cv::Mat& frame) = 0;
};

// Same format as LogLoader.py
class BinSource : public FrameSource {
public:
    explicit BinSource(const std::string& path) : file_(path, std::ios::binary)
    {
        if (!file_) {
            throw std::runtime_error("cannot open " + path);
        }
    }

    bool Read(cv::Mat& frame) override
    {
        frame.create(1080, 1920, CV_8UC3);
        const std::streamsize size = static_cast<std::streamsize>(frame.total() * frame.elemSize());
        file_.read(reinterpret_cast<char*>(frame.data), size);

        return file_.gcount() == size;
    }

private:
    std::ifstream file_;
};

class ImageSource : public FrameSource {
public:
    explicit ImageSource(std::vector<std::string> paths) : paths_(std::move(paths)) {}

    bool Read(cv::Mat& frame) override
    {
        if (index_ >= paths_.size()) {
            return false;
        }

        const std::string& path = paths_[index_++];
        frame = cv::imread(path, cv::IMREAD_COLOR);

        if (frame.empty()) {
            throw std::runtime_error("cannot read " + path);
        }

        return true;
    }

private:
    std::vector<std::string> paths_;
    size_t index_ = 0;
};

std::unique_ptr<FrameSource> OpenSource(const std::string& input, const std::string& root)
{
    const std::string extension = fs::path(input).extension().string();

    if (extension == ".bin" || extension == ".dat") {
        return std::make_unique<BinSource>(input);
    }

    if (extension != ".txt") {
        return std::make_unique<ImageSource>(std::vector<std::string>{input});
    }

    std::ifstream file(input);

    if (!file) {
        throw std::runtime_error("cannot open " + input);
    }

    // Only the first column is used, so list/*.txt of CULane can be given as it is
    std::vector<std::string> paths;
    std::string line;

    while (std::getline(file, line)) {
        const std::string path = line.substr(0, line.find_first_of(" \t\r"));

        if (!path.empty()) {
            paths.push_back(root.empty() ? path : root + "/" + path);
        }
    }

    return std::make_unique<ImageSource>(std::move(paths));
}

erfnet::Provider ParseProvider(const std::string& name)
{
    if (name == "tensorrt") {
        return erfnet::Provider::kTensorrt;
    }

    if (name == "cuda") {
        return erfnet::Provider::kCuda;
    }

    if (name == "cpu") {
        return erfnet::Provider::kCpu;
    }

    throw std::invalid_argument("unknown provider " + name);
}

int Run(int argc, char** argv)
{
    cv::CommandLineParser parser(argc, argv, kKeys);

    if (parser.has("help") || !parser.has("model") || !parser.has("input")) {
        parser.printMessage();
        return parser.has("help") ? 0 : 1;
    }

    erfnet::DetectorConfig config;
    config.model_path = parser.get<std::string>("model");
    config.threshold = parser.get<float>("threshold");
    config.fit_params.curve = parser.has("curve");
    config.fit = parser.has("fit") || config.fit_params.curve;
    config.provider = ParseProvider(parser.get<std::string>("provider"));
    config.cache_dir = parser.get<std::string>("cache");

    const std::string precision = parser.get<std::string>("precision");

    if (precision != "fp16" && precision != "fp32") {
        throw std::invalid_argument("unknown precision " + precision);
    }

    config.fp16 = precision == "fp16";

    const std::string input = parser.get<std::string>("input");
    const std::string root = parser.get<std::string>("root");
    const std::string output = parser.get<std::string>("output");
    const bool save_mask = parser.has("save_mask");
    const bool show = parser.has("show");

    if (!parser.check()) {
        parser.printErrors();
        return 1;
    }

    if (!output.empty()) {
        fs::create_directories(output);
    }

    const std::unique_ptr<FrameSource> source = OpenSource(input, root);
    erfnet::LaneDetector detector(config);

    cv::Mat frame;
    int count = 0;
    double preprocess_ms = 0.0, inference_ms = 0.0, postprocess_ms = 0.0;

    while (source->Read(frame)) {
        const erfnet::LaneResult result = detector.Detect(frame);

        preprocess_ms += result.preprocess_ms;
        inference_ms += result.inference_ms;
        postprocess_ms += result.postprocess_ms;

        if (!output.empty()) {
            char name[32];
            std::snprintf(name, sizeof(name), "%06d.png", count);
            const std::string path = (fs::path(output) / name).string();

            if (!cv::imwrite(path, save_mask ? result.lane_map : erfnet::DrawOverlay(result))) {
                throw std::runtime_error("cannot write " + path);
            }
        }

        ++count;

        if (show) {
            cv::imshow("Est", erfnet::DrawOverlay(result));

            if (cv::waitKey(1) == 27) {
                break;
            }
        }
    }

    if (count == 0) {
        throw std::runtime_error("no frame in " + input);
    }

    std::printf("frames: %d, preprocess: %.2f ms, inference: %.2f ms, postprocess: %.2f ms\n", count,
                preprocess_ms / count, inference_ms / count, postprocess_ms / count);

    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        return Run(argc, argv);
    }
    catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
}
