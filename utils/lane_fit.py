import cv2
import numpy as np

MIN_POINTS = 20

# A Curve is Used Only if the Lane is Long, Clearly Bent and Fitted Better than a Straight Line
CURVE_MIN_ROWS = 60
CURVE_MIN_BEND = 5.0
CURVE_MAX_COST_RATIO = 0.8
CURVE_RIDGE = 1e-3
CURVE_HORIZON_OFFSETS = (3, 8, 15, 30)

# The Far End Which Turns Back is Removed if Less than this Ratio of it is Close to Lane Pixels
HOOK_MIN_BACK = 3
HOOK_MIN_SUPPORT = 0.4
HOOK_RADIUS = 2

def remove_small_components(mask, min_area):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity = 8)

    if num < 2:
        return mask

    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False

    return keep[labels].astype(np.uint8)

def fit_cost(dist, prob):
    return np.sum(np.minimum(dist, 12.0) ** 2 * prob) / np.sum(prob)

def trim_hook(points, mask):
    # Some Lanes Really Turn Back in the Image, so the Hook is Kept if the Model Supports it
    # The Turning Point must be in the Far Half, otherwise it is the Lane itself which is Bent
    xs = points[:, 0]
    turn = 0

    for i in (int(xs.argmin()), int(xs.argmax())):
        if i <= (len(xs) - 1) // 2 and abs(xs[i] - xs[0]) > abs(xs[turn] - xs[0]):
            turn = i

    if abs(xs[turn] - xs[0]) < HOOK_MIN_BACK:
        return points

    height, width = mask.shape
    r = HOOK_RADIUS
    total, support = 0, 0

    for i in range(turn):
        x, y = points[i]
        left, right = min(x, points[i + 1, 0]), max(x, points[i + 1, 0])

        for px in range(left, right + 1):
            total += 1

            if -r <= px < width + r:
                support += bool(mask[max(y - r, 0):y + r + 1, max(px - r, 0):px + r + 1].any())

    return points if support >= HOOK_MIN_SUPPORT * total else points[turn:]

def fit_curve(x, y, prob, line_cost, height, width, min_length):
    # Fit x = a * y + b + c / (y - h), Straight Near the Vehicle and Bent Near the Horizon h
    half = height / 2
    u = (y - half) / half
    best = None

    for offset in CURVE_HORIZON_OFFSETS:
        horizon = y.min() - offset
        inverse = 10.0 / (y - horizon)
        basis = np.stack([u, np.ones(len(y)), inverse], axis = 1)
        keep = np.ones(len(y), dtype = bool)

        for _ in range(4):
            if keep.sum() < MIN_POINTS or np.ptp(y[keep]) < 5:
                break

            weighted = basis[keep] * prob[keep][:, None]
            normal = basis[keep].T @ weighted + 1e-9 * np.eye(3)
            normal[2, 2] += CURVE_RIDGE * prob[keep].sum()
            coef = np.linalg.solve(normal, weighted.T @ x[keep])
            slope = coef[0] / half - coef[2] * inverse ** 2 / 10.0
            dist = np.abs(basis @ coef - x) / np.sqrt(1 + slope ** 2)
            keep = dist < max(6.0, 2 * np.median(dist[keep]))
        else:
            cost = fit_cost(dist, prob)

            if keep.sum() >= MIN_POINTS and (best is None or cost < best[0]):
                best = (cost, coef, horizon, y[keep].min(), y[keep].max())

    if best is None or best[0] > CURVE_MAX_COST_RATIO * line_cost:
        return None

    _, coef, horizon, y_top, y_bottom = best
    rows = y_bottom - y_top + 1
    ys = np.arange(y_top, height)
    xs = coef[0] * (ys - half) / half + coef[1] + coef[2] * 10.0 / np.maximum(ys - horizon, 1)
    slope = (xs[rows - 1] - xs[0]) / (rows - 1)
    chord = xs[0] + slope * (ys[:rows] - y_top)
    bend = np.max(np.abs(xs[:rows] - chord)) / np.sqrt(1 + slope ** 2)

    if rows < CURVE_MIN_ROWS or bend < CURVE_MIN_BEND or np.hypot(slope * (rows - 1), rows - 1) < min_length:
        return None

    valid = (xs > -width) & (xs < 2 * width)

    return np.round(np.stack([xs, ys], axis = 1)[valid]).astype(np.int32)

def fit_line(mask, prob, min_length, curve = False):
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

    if curve:
        lane_prob = weight ** 2
        points = fit_curve(x, y, lane_prob, fit_cost(dist, lane_prob), height, mask.shape[1], min_length)

        if points is not None:
            return trim_hook(points, mask)

    y_top, y_bottom = y[keep].min(), y[keep].max()

    if np.hypot(a / half * (y_bottom - y_top), y_bottom - y_top) < min_length:
        return None

    ys = np.array([y_top, height - 1])
    xs = a * (ys - half) / half + b

    return np.round(np.stack([xs, ys], axis = 1)).astype(np.int32)

def fit_lanes(idx_max, lane_pred, min_area = 50, min_length = 80, thickness = 4, curve = False):
    """
    idx_max: (H, W), 0 is Background and 1 ~ N are Lanes
    lane_pred: (H, W, N), Lane Probabilities without Background
    curve: Fit a Curve to Clearly Bent Lanes, otherwise All Lanes are Assumed to be Straight
    """
    output = np.zeros(idx_max.shape, dtype = np.uint8)

    for i in range(lane_pred.shape[2]):
        mask = remove_small_components((idx_max == i + 1).astype(np.uint8), min_area)
        line = fit_line(mask, lane_pred[:, :, i], min_length, curve)

        if line is not None:
            cv2.polylines(output, [line], False, i + 1, thickness)

    return output.astype(np.int32)
