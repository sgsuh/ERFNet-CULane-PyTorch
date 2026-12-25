import cv2
import numpy as np

MIN_POINTS = 20

def remove_small_components(mask, min_area):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity = 8)

    if num < 2:
        return mask

    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False

    return keep[labels].astype(np.uint8)

def fit_line(mask, prob, min_length):
    # Fit x = a * y + b with Outlier Rejection and Extend it to the Bottom of the Image
    height = mask.shape[0]
    y, x = np.nonzero(mask)

    if len(y) < MIN_POINTS:
        return None

    # Normalize y for Numerical Stability
    half = height / 2
    u = (y - half) / half
    weight = np.sqrt(prob[y, x].astype(np.float64))
    keep = np.ones(len(y), dtype = bool)

    for _ in range(4):
        if keep.sum() < MIN_POINTS or np.ptp(y[keep]) < 5:
            return None

        a, b = np.polyfit(u[keep], x[keep], 1, w = weight[keep])
        dist = np.abs(a * u + b - x) / np.sqrt(1 + (a / half) ** 2)
        keep = dist < max(6.0, 2 * np.median(dist[keep]))

    if keep.sum() < MIN_POINTS:
        return None

    y_top, y_bottom = y[keep].min(), y[keep].max()

    if np.hypot(a / half * (y_bottom - y_top), y_bottom - y_top) < min_length:
        return None

    ys = np.array([y_top, height - 1])
    xs = a * (ys - half) / half + b

    return np.round(np.stack([xs, ys], axis = 1)).astype(np.int32)

def fit_lanes(idx_max, lane_pred, min_area = 50, min_length = 80, thickness = 4):
    """
    idx_max: (H, W), 0 is Background and 1 ~ N are Lanes
    lane_pred: (H, W, N), Lane Probabilities without Background
    Lanes are Assumed to be Straight, so Curved Lanes can Get Worse
    """
    output = np.zeros(idx_max.shape, dtype = np.uint8)

    for i in range(lane_pred.shape[2]):
        mask = remove_small_components((idx_max == i + 1).astype(np.uint8), min_area)
        line = fit_line(mask, lane_pred[:, :, i], min_length)

        if line is not None:
            cv2.polylines(output, [line], False, i + 1, thickness)

    return output.astype(np.int32)
