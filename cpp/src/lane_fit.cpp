#include "lane_fit.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace erfnet {
namespace {

constexpr int kMinPoints = 20;
constexpr int kNumIterations = 4;

// A curve is used only if the lane is long, clearly bent and fitted better than a straight line
constexpr int kCurveMinRows = 60;
constexpr double kCurveMinBend = 5.0;
constexpr double kCurveMaxCostRatio = 0.8;
constexpr double kCurveRidge = 1e-3;
constexpr std::array<int, 4> kCurveHorizonOffsets = {3, 8, 15, 30};

// The far end which turns back is removed if less than this ratio of it is close to lane pixels
constexpr int kHookMinBack = 3;
constexpr double kHookMinSupport = 0.4;
constexpr int kHookRadius = 2;

struct Sample {
    int x;
    int y;
    double u;       // Normalized y
    double weight;
    double dist = 0.0;
    bool keep = true;
};

struct Stats {
    int count = 0;
    int y_top = 0;
    int y_bottom = 0;
};

Stats GetStats(const std::vector<Sample>& samples)
{
    Stats stats;

    for (const Sample& s : samples) {
        if (!s.keep) {
            continue;
        }

        stats.y_top = stats.count == 0 ? s.y : std::min(stats.y_top, s.y);
        stats.y_bottom = stats.count == 0 ? s.y : std::max(stats.y_bottom, s.y);
        ++stats.count;
    }

    return stats;
}

double Median(std::vector<double>& values)
{
    const size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    const double upper = values[mid];

    if (values.size() % 2 == 1) {
        return upper;
    }

    return (*std::max_element(values.begin(), values.begin() + mid) + upper) / 2.0;
}

// Weighted least squares of x = a * u + b
void SolveLine(const std::vector<Sample>& samples, double& a, double& b)
{
    double sw = 0.0, su = 0.0, sx = 0.0;

    for (const Sample& s : samples) {
        if (s.keep) {
            sw += s.weight;
            su += s.weight * s.u;
            sx += s.weight * s.x;
        }
    }

    const double mean_u = su / sw;
    const double mean_x = sx / sw;
    double suu = 0.0, sux = 0.0;

    for (const Sample& s : samples) {
        if (s.keep) {
            suu += s.weight * (s.u - mean_u) * (s.u - mean_u);
            sux += s.weight * (s.u - mean_u) * (s.x - mean_x);
        }
    }

    a = sux / suu;
    b = mean_x - a * mean_u;
}

// Bounding box of each lane, so that only a small part of the image is processed
std::array<cv::Rect, kNumLanes> GetBoundingBoxes(const cv::Mat& lane_map)
{
    std::array<int, kNumLanes + 1> left, right, top, bottom;
    left.fill(lane_map.cols);
    right.fill(-1);
    top.fill(lane_map.rows);
    bottom.fill(-1);

    for (int y = 0; y < lane_map.rows; ++y) {
        const uchar* row = lane_map.ptr<uchar>(y);

        for (int x = 0; x < lane_map.cols; ++x) {
            const int lane = row[x];

            if (lane != 0 && lane <= kNumLanes) {
                left[lane] = std::min(left[lane], x);
                right[lane] = std::max(right[lane], x);
                top[lane] = std::min(top[lane], y);
                bottom[lane] = y;
            }
        }
    }

    std::array<cv::Rect, kNumLanes> boxes;

    for (int i = 0; i < kNumLanes; ++i) {
        if (right[i + 1] >= 0) {
            boxes[i] = cv::Rect(cv::Point(left[i + 1], top[i + 1]), cv::Point(right[i + 1] + 1, bottom[i + 1] + 1));
        }
    }

    return boxes;
}

std::vector<Sample> CollectSamples(const cv::Mat& lane_map, const cv::Mat& prob, int lane, const cv::Rect& box, int min_area)
{
    cv::Mat labels, stats, centroids;
    cv::connectedComponentsWithStats(lane_map(box) == lane, labels, stats, centroids, 8, CV_32S);

    const double half = lane_map.rows / 2.0;
    std::vector<Sample> samples;

    for (int y = box.y; y < box.y + box.height; ++y) {
        const int* label_row = labels.ptr<int>(y - box.y);
        const float* prob_row = prob.ptr<float>(y);

        for (int x = box.x; x < box.x + box.width; ++x) {
            const int label = label_row[x - box.x];

            if (label != 0 && stats.at<int>(label, cv::CC_STAT_AREA) >= min_area) {
                samples.push_back({x, y, (y - half) / half, prob_row[x]});
            }
        }
    }

    return samples;
}

// Repeat fitting and outlier rejection. update() fits kept samples and sets dist of all samples.
template <typename Update>
std::optional<Stats> FitRobust(std::vector<Sample>& samples, const Update& update)
{
    std::vector<double> kept;

    for (Sample& s : samples) {
        s.keep = true;
    }

    for (int i = 0; i < kNumIterations; ++i) {
        const Stats stats = GetStats(samples);

        if (stats.count < kMinPoints || stats.y_bottom - stats.y_top < 5) {
            return std::nullopt;
        }

        update();
        kept.clear();

        for (const Sample& s : samples) {
            if (s.keep) {
                kept.push_back(s.dist);
            }
        }

        const double limit = std::max(6.0, 2.0 * Median(kept));

        for (Sample& s : samples) {
            s.keep = s.dist < limit;
        }
    }

    const Stats stats = GetStats(samples);

    if (stats.count < kMinPoints) {
        return std::nullopt;
    }

    return stats;
}

double FitCost(const std::vector<Sample>& samples)
{
    double cost = 0.0, sw = 0.0;

    for (const Sample& s : samples) {
        const double dist = std::min(s.dist, 12.0);
        cost += dist * dist * s.weight;
        sw += s.weight;
    }

    return cost / sw;
}

// Some lanes really turn back in the image, so the hook is kept if the model supports it.
// The turning point must be in the far half, otherwise it is the lane itself which is bent.
void TrimHook(Line& line, const std::vector<Sample>& samples, const cv::Size& size)
{
    const auto by_x = [](const cv::Point& a, const cv::Point& b) { return a.x < b.x; };
    const int last = static_cast<int>(line.size()) - 1;
    int turn = 0;

    for (const auto& it : {std::min_element(line.begin(), line.end(), by_x),
                           std::max_element(line.begin(), line.end(), by_x)}) {
        const int i = static_cast<int>(it - line.begin());

        if (i <= last / 2 && std::abs(line[i].x - line[0].x) > std::abs(line[turn].x - line[0].x)) {
            turn = i;
        }
    }

    if (std::abs(line[turn].x - line[0].x) < kHookMinBack) {
        return;
    }

    cv::Mat mask = cv::Mat::zeros(size, CV_8UC1);

    for (const Sample& s : samples) {
        mask.at<uchar>(s.y, s.x) = 1;
    }

    const cv::Rect image(cv::Point(0, 0), size);
    int total = 0, support = 0;

    for (int i = 0; i < turn; ++i) {
        const auto range = std::minmax(line[i].x, line[i + 1].x);

        for (int x = range.first; x <= range.second; ++x) {
            const cv::Rect box(x - kHookRadius, line[i].y - kHookRadius, 2 * kHookRadius + 1, 2 * kHookRadius + 1);
            const cv::Rect valid = box & image;
            ++total;

            if (!valid.empty() && cv::countNonZero(mask(valid)) > 0) {
                ++support;
            }
        }
    }

    if (support < kHookMinSupport * total) {
        line.erase(line.begin(), line.begin() + turn);
    }
}

// Fit x = a * u + b + c / (y - h), straight near the vehicle and bent near the horizon h
std::optional<Line> FitCurve(std::vector<Sample>& samples, double line_cost, const cv::Size& size, double min_length)
{
    const double half = size.height / 2.0;
    const int y_first = samples.front().y;  // Samples are in row order
    double best_cost = kCurveMaxCostRatio * line_cost;
    std::optional<Stats> best_stats;
    cv::Vec3d best_coef;
    int best_horizon = 0;

    for (const int offset : kCurveHorizonOffsets) {
        const int horizon = y_first - offset;
        cv::Vec3d coef;

        const std::optional<Stats> stats = FitRobust(samples, [&] {
            cv::Matx33d normal = cv::Matx33d::eye() * 1e-9;
            cv::Vec3d target(0.0, 0.0, 0.0);
            double sw = 0.0;

            for (const Sample& s : samples) {
                if (s.keep) {
                    const cv::Vec3d basis(s.u, 1.0, 10.0 / (s.y - horizon));
                    normal += (basis * s.weight) * basis.t();
                    target += basis * (s.weight * s.x);
                    sw += s.weight;
                }
            }

            normal(2, 2) += kCurveRidge * sw;
            coef = normal.solve(target, cv::DECOMP_LU);

            for (Sample& s : samples) {
                const double inverse = 10.0 / (s.y - horizon);
                const double slope = coef[0] / half - coef[2] * inverse * inverse / 10.0;
                s.dist = std::abs(coef[0] * s.u + coef[1] + coef[2] * inverse - s.x) / std::sqrt(1.0 + slope * slope);
            }
        });

        if (!stats) {
            continue;
        }

        const double cost = FitCost(samples);

        if (best_stats ? cost < best_cost : cost <= best_cost) {
            best_cost = cost;
            best_stats = stats;
            best_coef = coef;
            best_horizon = horizon;
        }
    }

    if (!best_stats) {
        return std::nullopt;
    }

    const auto x_at = [&](int y) {
        return best_coef[0] * (y - half) / half + best_coef[1] + best_coef[2] * 10.0 / std::max(y - best_horizon, 1);
    };
    const int y_top = best_stats->y_top;
    const int dy = best_stats->y_bottom - y_top;

    if (dy + 1 < kCurveMinRows) {
        return std::nullopt;
    }

    const double x_top = x_at(y_top);
    const double slope = (x_at(y_top + dy) - x_top) / dy;
    double bend = 0.0;

    for (int i = 0; i <= dy; ++i) {
        bend = std::max(bend, std::abs(x_at(y_top + i) - (x_top + slope * i)));
    }

    if (bend / std::sqrt(1.0 + slope * slope) < kCurveMinBend || std::hypot(slope * dy, dy) < min_length) {
        return std::nullopt;
    }

    // Extend the curve to the bottom of the image
    Line line;

    for (int y = y_top; y < size.height; ++y) {
        const double x = x_at(y);

        if (x > -size.width && x < 2 * size.width) {
            line.emplace_back(static_cast<int>(std::nearbyint(x)), y);
        }
    }

    TrimHook(line, samples, size);

    return line;
}

std::optional<Line> FitLine(std::vector<Sample>& samples, const cv::Size& size, const FitParams& params)
{
    const int height = size.height;
    const double half = height / 2.0;
    double a = 0.0, b = 0.0;

    const std::optional<Stats> stats = FitRobust(samples, [&] {
        SolveLine(samples, a, b);
        const double norm = std::sqrt(1.0 + (a / half) * (a / half));

        for (Sample& s : samples) {
            s.dist = std::abs(a * s.u + b - s.x) / norm;
        }
    });

    if (!stats) {
        return std::nullopt;
    }

    if (params.curve) {
        if (std::optional<Line> curve = FitCurve(samples, FitCost(samples), size, params.min_length)) {
            return curve;
        }
    }

    const double dy = stats->y_bottom - stats->y_top;

    if (std::hypot(a / half * dy, dy) < params.min_length) {
        return std::nullopt;
    }

    // Extend the line to the bottom of the image
    const auto x_at = [&](int y) { return static_cast<int>(std::nearbyint(a * (y - half) / half + b)); };

    return Line{{x_at(stats->y_top), stats->y_top}, {x_at(height - 1), height - 1}};
}

}  // namespace

Lines FitLanes(const cv::Mat& lane_map, const cv::Mat& lane_prob, const FitParams& params)
{
    CV_Assert(lane_map.type() == CV_8UC1 && lane_prob.type() == CV_32FC1);
    CV_Assert(lane_map.size() == lane_prob.size());

    const std::array<cv::Rect, kNumLanes> boxes = GetBoundingBoxes(lane_map);
    Lines lines;

    for (int i = 0; i < kNumLanes; ++i) {
        if (boxes[i].empty()) {
            continue;
        }

        std::vector<Sample> samples = CollectSamples(lane_map, lane_prob, i + 1, boxes[i], params.min_area);
        lines[i] = FitLine(samples, lane_map.size(), params);
    }

    return lines;
}

cv::Mat DrawLines(const Lines& lines, const cv::Size& size, int thickness)
{
    cv::Mat output = cv::Mat::zeros(size, CV_8UC1);

    for (int i = 0; i < kNumLanes; ++i) {
        if (lines[i]) {
            cv::polylines(output, *lines[i], false, cv::Scalar(i + 1), thickness);
        }
    }

    return output;
}

}  // namespace erfnet
