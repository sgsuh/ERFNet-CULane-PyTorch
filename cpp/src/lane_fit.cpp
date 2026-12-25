#include "lane_fit.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace erfnet {
namespace {

constexpr int kMinPoints = 20;
constexpr int kNumIterations = 4;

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

std::optional<Line> FitLine(std::vector<Sample>& samples, int height, double min_length)
{
    const double half = height / 2.0;
    double a = 0.0, b = 0.0;
    std::vector<double> kept;

    for (int i = 0; i < kNumIterations; ++i) {
        const Stats stats = GetStats(samples);

        if (stats.count < kMinPoints || stats.y_bottom - stats.y_top < 5) {
            return std::nullopt;
        }

        SolveLine(samples, a, b);

        const double norm = std::sqrt(1.0 + (a / half) * (a / half));
        kept.clear();

        for (Sample& s : samples) {
            s.dist = std::abs(a * s.u + b - s.x) / norm;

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

    const double dy = stats.y_bottom - stats.y_top;

    if (std::hypot(a / half * dy, dy) < min_length) {
        return std::nullopt;
    }

    // Extend the line to the bottom of the image
    const auto x_at = [&](int y) { return static_cast<int>(std::nearbyint(a * (y - half) / half + b)); };

    return Line{{x_at(stats.y_top), stats.y_top}, {x_at(height - 1), height - 1}};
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
        lines[i] = FitLine(samples, lane_map.rows, params.min_length);
    }

    return lines;
}

cv::Mat DrawLines(const Lines& lines, const cv::Size& size, int thickness)
{
    cv::Mat output = cv::Mat::zeros(size, CV_8UC1);

    for (int i = 0; i < kNumLanes; ++i) {
        if (lines[i]) {
            const std::vector<cv::Point> points = {lines[i]->top, lines[i]->bottom};
            cv::polylines(output, points, false, cv::Scalar(i + 1), thickness);
        }
    }

    return output;
}

}  // namespace erfnet
