"""Following points from drawing to drawing."""
import cv2
import numpy as np


def _step(a, b, p, window):
    """Lucas-Kanade there and back; the distance between start and return says how far to trust each point"""
    how = dict(winSize=(window, window), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .005))
    p = np.float32(p).reshape(-1, 1, 2)
    q, ok1, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **how)
    r, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **how)
    err = np.hypot(*(r - p)[:, 0].T)
    err[(ok1.ravel() == 0) | (ok2.ravel() == 0)] = np.inf
    return q[:, 0], err


def follow(frames, numbers, anchors, window=21):
    """Where the points are in each of the frames `numbers` (usually the first frame of every drawing).

    anchors  {frame number: points}, read by eye. One is enough to start. Where the sheet shows points sliding off,
             read them again there and add an anchor: between two anchors the points are followed from both
             sides and blended, so an error cannot pile up.
    Returns {frame number: points} and {frame number: worst there-and-back error in pixels}."""
    numbers = sorted(set(numbers) | set(anchors))
    grey = {i: cv2.cvtColor(np.ascontiguousarray(frames[i]), cv2.COLOR_BGR2GRAY) for i in numbers}
    anchors = {i: np.float32(p) for i, p in anchors.items()}

    def walk(order):
        at, err, p = {}, {}, None
        for before, i in zip([None] + order[:-1], order):
            if i in anchors:
                p, e = anchors[i], np.zeros(len(anchors[i]))
            elif p is not None:
                p, e = _step(grey[before], grey[i], p, window)
            if p is not None:
                at[i], err[i] = p, float(e.max())
        return at, err

    (fore, fe), (back, be) = walk(numbers), walk(numbers[::-1])
    keys = sorted(anchors)
    points, error = {}, {}
    for k, i in enumerate(numbers):
        if i in fore and i in back:
            a, b = max(j for j in keys if j <= i), min(j for j in keys if j >= i)
            ka, kb = numbers.index(a), numbers.index(b)
            t = 0 if a == b else (k - ka) / (kb - ka)
            points[i], error[i] = fore[i] * (1 - t) + back[i] * t, max(fe[i], be[i])
        else:
            points[i], error[i] = (fore[i], fe[i]) if i in fore else (back[i], be[i])
    return points, error


def fit(before, after, reach=2.0):
    """The shift, turn and size change that carries one set of points onto the other, ignoring points more than `reach`
    pixels off. For a part that keeps its shape (a foot, a hat) this is steadier than the followed points themselves."""
    m, _ = cv2.estimateAffinePartial2D(np.float32(before), np.float32(after), method=cv2.RANSAC, ransacReprojThreshold=reach)
    if m is None:
        raise ValueError("these points do not move together")
    return m


def move(m, points):
    """points carried along by what fit() found"""
    return np.asarray(points, float) @ m[:, :2].T + m[:, 2]
