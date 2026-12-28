"""Pictures to look at: a grid for reading off points, and sheets that show every drawing enlarged."""
import cv2
import numpy as np

PINK, CYAN = (255, 0, 255), (255, 255, 0)


def cut(frame, box, zoom):
    """the box, enlarged. Parts outside the picture are grey"""
    x, y, w, h = [int(round(v)) for v in box]
    H, W = frame.shape[:2]
    out = np.full((h, w, 3), 60, np.uint8)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 > x0 and y1 > y0:
        out[y0 - y:y1 - y, x0 - x:x1 - x] = frame[y0:y1, x0:x1]
    return cv2.resize(out, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)


def label(picture, text):
    for colour, width in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(picture, str(text), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, colour, width, cv2.LINE_AA)
    return picture


def grid(frame, box, zoom=8, step=10):
    """The box enlarged, with lines every `step` pixels, labelled in the clip's own pixel coordinates.
    A line runs through the middle of the pixel it names."""
    x, y, w, h = [int(round(v)) for v in box]
    out = cut(frame, (x, y, w, h), zoom)
    for vertical, first, size in ((True, x, w), (False, y, h)):
        for v in range(-(-first // step) * step, first + size, step):
            p = int((v - first + .5) * zoom)
            a, b = ((p, 0), (p, out.shape[0])) if vertical else ((0, p), (out.shape[1], p))
            cv2.line(out, a, b, CYAN, 1)
            at = (p + 2, out.shape[0] - 5) if vertical else (2, p - 3)
            cv2.putText(out, str(v), at, cv2.FONT_HERSHEY_SIMPLEX, .42, PINK, 1, cv2.LINE_AA)
    return out


def mark(picture, points, box, zoom):
    """numbered dots on a picture made by cut() or grid(), to check points against the drawing"""
    for n, p in enumerate(np.asarray(points, float)):
        q = tuple(int(v) for v in (p - box[:2] + .5) * zoom)
        cv2.circle(picture, q, 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(picture, str(n), (q[0] + 4, q[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 1, cv2.LINE_AA)
    return picture


def tile(pictures, columns):
    """pictures of one size, in rows"""
    pictures = list(pictures)
    pictures += [np.zeros_like(pictures[0])] * (-len(pictures) % columns)
    return np.vstack([np.hstack(pictures[k:k + columns]) for k in range(0, len(pictures), columns)])


def contact_sheet(frames, numbers, box, zoom=3, columns=6):
    """The same area of many frames, enlarged and numbered. box may be a function of the frame number,
    for a character that walks across the picture (keep its width and height the same)"""
    at = box if callable(box) else lambda i: box
    return tile([label(cut(frames[i], at(i), zoom), i) for i in numbers], columns)
