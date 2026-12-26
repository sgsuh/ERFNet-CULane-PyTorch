#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "camera.h"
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
    "{marking     |      | find stop lines and crosswalks, needs a model exported with --marking or without --lane_only }"
    "{stop_threshold | 0.35 | minimum probability of stop lines, a lower value finds more but also more wrong ones }"
    "{ego         |      | keep only stop lines and crosswalks on the path of the vehicle, needs --marking }"
    "{camera      |      | camera calibration file to calculate distances, see camera_example.cfg }"
    "{auto_pitch  |      | replace pitch of the camera file with the one estimated from lanes, needs --camera }"
    "{result      |      | file to save lanes, stop lines and crosswalks as a json per line }"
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

// A straight line has only 2 points, so points are added to get distances along it
erfnet::Line Resample(const erfnet::Line& line, int step)
{
    erfnet::Line output;

    for (size_t i = 0; i + 1 < line.size(); ++i) {
        const cv::Point d = line[i + 1] - line[i];
        const int num = std::max(1, std::max(std::abs(d.x), std::abs(d.y)) / step);

        for (int k = 0; k < num; ++k) {
            output.emplace_back(cvRound(line[i].x + static_cast<double>(d.x) * k / num),
                                cvRound(line[i].y + static_cast<double>(d.y) * k / num));
        }
    }

    if (!line.empty()) {
        output.push_back(line.back());
    }

    return output;
}

// Lanes are evenly sampled from top to bottom. Points outside the image are removed.
erfnet::Line SampleLane(const erfnet::Line& line, const cv::Size& size)
{
    constexpr int kRowStep = 20;
    erfnet::Line output;

    for (size_t i = 0; i + 1 < line.size(); ++i) {
        const cv::Point& a = line[i];
        const cv::Point& b = line[i + 1];

        for (int y = (a.y + kRowStep - 1) / kRowStep * kRowStep; y < b.y; y += kRowStep) {
            const int x = cvRound(a.x + static_cast<double>(b.x - a.x) * (y - a.y) / (b.y - a.y));

            if (x >= 0 && x < size.width) {
                output.emplace_back(x, y);
            }
        }
    }

    return output;
}

std::vector<std::optional<cv::Point2d>> ToGround(const erfnet::GroundProjector& projector, const erfnet::Line& line)
{
    std::vector<std::optional<cv::Point2d>> output;

    for (const cv::Point& p : line) {
        output.push_back(projector.ToGround(p));
    }

    return output;
}

// Forward distance to the part which is closest to the driving direction
std::optional<double> GetDistance(const erfnet::GroundProjector& projector, const erfnet::Line& line)
{
    std::optional<cv::Point2d> best;

    for (const std::optional<cv::Point2d>& p : ToGround(projector, Resample(line, 10))) {
        if (p && (!best || std::abs(p->y) < std::abs(best->y) - 1e-6 ||
                  (std::abs(p->y) < std::abs(best->y) + 1e-6 && p->x < best->x))) {
            best = p;
        }
    }

    return best ? std::optional<double>(best->x) : std::nullopt;
}

// The nearest edge of a crosswalk in the driving direction
std::optional<double> GetNearestDistance(const erfnet::GroundProjector& projector, erfnet::Line polygon)
{
    if (!polygon.empty()) {
        polygon.push_back(polygon.front());
    }

    // Half of the vehicle width
    constexpr double kMaxLateral = 1.0;
    const std::vector<std::optional<cv::Point2d>> points = ToGround(projector, Resample(polygon, 4));
    std::optional<double> ahead, any;

    for (const std::optional<cv::Point2d>& p : points) {
        if (p) {
            any = any ? std::min(*any, p->x) : p->x;

            if (std::abs(p->y) <= kMaxLateral) {
                ahead = ahead ? std::min(*ahead, p->x) : p->x;
            }
        }
    }

    return ahead ? ahead : any;
}

class ResultWriter {
public:
    ResultWriter(const std::string& path, const erfnet::GroundProjector* projector, bool marking)
        : file_(path), projector_(projector), marking_(marking)
    {
        if (!file_) {
            throw std::runtime_error("cannot open " + path);
        }

        file_ << std::fixed << std::setprecision(2);
    }

    void Write(int index, const erfnet::LaneResult& result, const cv::Size& size)
    {
        file_ << "{\"frame\": " << index << ", \"lanes\": [";
        const char* separator = "";

        for (int i = 0; i < erfnet::kNumLanes; ++i) {
            if (result.lines[i]) {
                file_ << separator << "{\"id\": " << i + 1;
                WritePoints(SampleLane(erfnet::ToFrame(*result.lines[i], size), size));
                file_ << "}";
                separator = ", ";
            }
        }

        file_ << "]";

        if (projector_) {
            file_ << ", \"pitch\": " << projector_->params().pitch;
        }

        // Not written if they are not searched
        if (marking_) {
            WriteMarkings(result, size);
        }

        file_ << "}\n";

        if (!file_) {
            throw std::runtime_error("cannot write the result file");
        }
    }

private:
    void WriteMarkings(const erfnet::LaneResult& result, const cv::Size& size)
    {
        const char* separator = "";
        file_ << ", \"stop_lines\": [";

        for (const erfnet::Line& line : result.stop_lines) {
            const erfnet::Line points = erfnet::ToFrame(line, size);
            file_ << separator << "{";
            WriteDistance(projector_ ? GetDistance(*projector_, points) : std::nullopt);
            WritePoints(points, false);
            file_ << "}";
            separator = ", ";
        }

        file_ << "], \"crosswalks\": [";
        separator = "";

        for (const erfnet::Line& polygon : result.crosswalks) {
            const erfnet::Line points = erfnet::ToFrame(polygon, size);
            file_ << separator << "{";
            WriteDistance(projector_ ? GetNearestDistance(*projector_, points) : std::nullopt);
            WritePoints(points, false);
            file_ << "}";
            separator = ", ";
        }

        file_ << "]";
    }

    void WriteDistance(const std::optional<double>& distance)
    {
        if (projector_) {
            file_ << "\"distance\": ";
            distance ? file_ << *distance : file_ << "null";
            file_ << ", ";
        }
    }

    void WritePoints(const erfnet::Line& points, bool comma = true)
    {
        file_ << (comma ? ", " : "") << "\"points\": [";

        for (size_t i = 0; i < points.size(); ++i) {
            file_ << (i ? ", " : "") << "[" << points[i].x << ", " << points[i].y << "]";
        }

        file_ << "]";

        if (projector_) {
            file_ << ", \"ground\": [";
            const std::vector<std::optional<cv::Point2d>> ground = ToGround(*projector_, points);

            for (size_t i = 0; i < ground.size(); ++i) {
                file_ << (i ? ", " : "");
                ground[i] ? file_ << "[" << ground[i]->x << ", " << ground[i]->y << "]" : file_ << "null";
            }

            file_ << "]";
        }
    }

    std::ofstream file_;
    const erfnet::GroundProjector* projector_;
    bool marking_;
};

cv::Mat DrawResult(const erfnet::LaneResult& result, const erfnet::GroundProjector* projector, const cv::Size& size)
{
    cv::Mat output = erfnet::DrawOverlay(result);

    if (!projector) {
        return output;
    }

    const auto draw = [&](const erfnet::Line& line, const std::optional<double>& distance, const cv::Scalar& color) {
        if (distance) {
            char text[32];
            std::snprintf(text, sizeof(text), "%.1fm", *distance);
            const cv::Rect box = cv::boundingRect(line);
            const cv::Point origin(box.x + box.width / 2 - 25, std::max(14, box.y - 5));
            cv::putText(output, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 4);
            cv::putText(output, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 1);
        }
    };

    for (const erfnet::Line& line : result.stop_lines) {
        draw(line, GetDistance(*projector, erfnet::ToFrame(line, size)), cv::Scalar(0, 255, 0));
    }

    for (const erfnet::Line& polygon : result.crosswalks) {
        draw(polygon, GetNearestDistance(*projector, erfnet::ToFrame(polygon, size)), cv::Scalar(255, 128, 255));
    }

    return output;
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
    config.marking = parser.has("marking");
    config.stop_threshold = parser.get<float>("stop_threshold");
    config.ego = parser.has("ego");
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
    const std::string camera = parser.get<std::string>("camera");
    const bool auto_pitch = parser.has("auto_pitch");
    const std::string result_path = parser.get<std::string>("result");
    const bool save_mask = parser.has("save_mask");
    const bool show = parser.has("show");

    if (!parser.check()) {
        parser.printErrors();
        return 1;
    }

    if (!output.empty()) {
        fs::create_directories(output);
    }

    std::unique_ptr<erfnet::GroundProjector> projector;
    std::unique_ptr<ResultWriter> writer;

    if (!camera.empty()) {
        projector = std::make_unique<erfnet::GroundProjector>(erfnet::LoadCamera(camera));

        // The driving direction is at the principal point if the camera faces forward
        config.center = static_cast<float>(projector->params().cx / projector->params().image_size.width);
    }

    if (auto_pitch && (!projector || !config.fit)) {
        throw std::invalid_argument("--auto_pitch needs --camera and --fit or --curve");
    }

    if (!result_path.empty()) {
        if (!config.fit) {
            throw std::invalid_argument("--result needs --fit or --curve");
        }

        writer = std::make_unique<ResultWriter>(result_path, projector.get(), config.marking);
    }

    const std::unique_ptr<FrameSource> source = OpenSource(input, root);
    erfnet::LaneDetector detector(config);

    cv::Mat frame;
    int count = 0;
    double preprocess_ms = 0.0, inference_ms = 0.0, postprocess_ms = 0.0;
    erfnet::PitchEstimator pitch_estimator;
    const double file_pitch = projector ? projector->params().pitch : 0.0;

    while (source->Read(frame)) {
        if (projector && frame.size() != projector->params().image_size) {
            throw std::runtime_error("the frame size is different from image_width and image_height of " + camera);
        }

        const erfnet::LaneResult result = detector.Detect(frame);

        if (projector) {
            erfnet::Lines lines;

            for (int i = 0; i < erfnet::kNumLanes; ++i) {
                if (result.lines[i]) {
                    lines[i] = erfnet::ToFrame(*result.lines[i], frame.size());
                }
            }

            if (const std::optional<double> pitch = projector->EstimatePitch(lines)) {
                pitch_estimator.Add(*pitch);
            }

            if (const std::optional<double> pitch = pitch_estimator.Get(); auto_pitch && pitch) {
                projector->SetPitch(*pitch);
            }
        }

        if (writer) {
            writer->Write(count, result, frame.size());
        }

        preprocess_ms += result.preprocess_ms;
        inference_ms += result.inference_ms;
        postprocess_ms += result.postprocess_ms;

        if (!output.empty()) {
            char name[32];
            std::snprintf(name, sizeof(name), "%06d.png", count);
            const std::string path = (fs::path(output) / name).string();

            if (!cv::imwrite(path, save_mask ? result.lane_map : DrawResult(result, projector.get(), frame.size()))) {
                throw std::runtime_error("cannot write " + path);
            }
        }

        ++count;

        if (show) {
            cv::imshow("Est", DrawResult(result, projector.get(), frame.size()));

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

    if (const std::optional<double> pitch = pitch_estimator.Get()) {
        std::printf("pitch: %.2f deg in the camera file, %.2f deg estimated from lanes of %d frames\n",
                    file_pitch, *pitch, pitch_estimator.count());
    }
    else if (projector && config.fit) {
        std::printf("pitch: %.2f deg in the camera file, not estimated (%d of %d frames with straight lanes)\n",
                    file_pitch, pitch_estimator.count(), erfnet::PitchEstimator::kMinCount);
    }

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
