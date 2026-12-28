"""Drawing flat shapes and ink lines at 8 times the size, then scaling them down onto the frame."""
import cv2
import numpy as np


def curve(points, steps=8, closed=False):
    """a smooth curve through the points (Catmull-Rom), `steps` pieces between neighbours"""
    p = np.asarray(points, float)
    if len(p) < 3:
        return p
    a = np.vstack([p[-1:], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, steps, endpoint=False)[:, None]
    out = []
    for k in range(1, len(a) - 2):
        p0, p1, p2, p3 = a[k - 1:k + 3]
        out.append(.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3))
    return np.vstack(out if closed else out + [p[-1:]])


def around(points, pad=8):
    """x, y, width, height of a box around points"""
    p = np.asarray(points, float)
    x, y = np.floor(p.min(0)).astype(int) - pad
    x1, y1 = np.ceil(p.max(0)).astype(int) + pad + 1
    return int(x), int(y), int(x1 - x), int(y1 - y)


class Layer:
    """A transparent sheet over part of the frame. Points and widths are in the clip's pixels; whole numbers are pixel
    centres, as on the grid sheets. Later shapes cover earlier ones."""

    def __init__(self, box, scale=8):
        self.box, self.scale = box, scale
        h, w = box[3] * scale, box[2] * scale
        self.colour = np.zeros((h, w, 3), np.uint8)
        self.alpha = np.zeros((h, w), np.uint8)

    def _big(self, points):
        """OpenCV takes whole numbers; these are sixteenths of a pixel of the big sheet"""
        p = (np.asarray(points, float) - self.box[:2] + .5) * self.scale - .5
        return np.round(p * 16).astype(np.int32)

    def _paint(self, m, colour, inside):
        if inside is not None:
            m &= inside
        self.colour[m > 0] = np.clip(np.round(colour), 0, 255)
        self.alpha[m > 0] = 1
        return m

    def fill(self, points, colour, inside=None):
        """One flat colour inside an outline. Returns the area painted; pass it as `inside` to keep
        a later shape (a stripe, a shadow) within this one."""
        m = np.zeros_like(self.alpha)
        cv2.fillPoly(m, [self._big(points)], 1, cv2.LINE_8, 4)
        return self._paint(m, colour, inside)

    def shade(self, points, share=.8, inside=None):
        """A flat shadow: darkens whatever this sheet already has there."""
        m = np.zeros_like(self.alpha)
        cv2.fillPoly(m, [self._big(points)], 1, cv2.LINE_8, 4)
        m &= self.alpha if inside is None else inside
        self.colour[m > 0] = np.round(self.colour[m > 0] * share)
        return m

    def ink(self, points, width, colour, taper=(1, 1), inside=None):
        """A line whose ends are `taper` times as thick as its middle: (.3, .3) thins at both ends, (1, 1) is even."""
        p = np.asarray(points, float)
        length = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        n = max(2, int(length[-1] * 2))
        u = np.linspace(0, length[-1], n)
        q = self._big(np.stack([np.interp(u, length, p[:, k]) for k in (0, 1)], 1))
        t = np.linspace(0, 1, n)
        ends = np.where(t < .5, taper[0], taper[1])
        wide = width * (ends + (1 - ends) * np.sin(np.pi * t))
        m = np.zeros_like(self.alpha)
        for k in range(n - 1):
            cv2.line(m, tuple(map(int, q[k])), tuple(map(int, q[k + 1])), 1, max(1, round(wide[k] * self.scale)), cv2.LINE_8, 4)
        return self._paint(m, colour, inside)

    def finish(self, soften=.4):
        """Scale down. `soften` is a slight blur, in pixels, so new lines are as soft as the ones already in the clip."""
        size = self.box[2:]
        a = self.alpha.astype(np.float32)
        small = [cv2.resize(q, size, interpolation=cv2.INTER_AREA) for q in (self.colour * a[..., None], a)]
        if soften:
            small = [cv2.GaussianBlur(q, (0, 0), soften) for q in small]
        return Patch(self.box, *small)


class Patch:
    """A finished drawing, ready to lay on every frame of a hold."""

    def __init__(self, box, colour, alpha):
        self.box, self.colour, self.alpha = box, colour, alpha      # colour is already multiplied by alpha

    def onto(self, frame, keep=None):
        """A copy of the frame with the drawing on it. keep: mask (0..1) of what must stay in front."""
        x, y, w, h = self.box
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        out = frame.copy()
        if x1 <= x0 or y1 <= y0:
            return out
        there, here = np.s_[y0:y1, x0:x1], np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
        show = np.ones((y1 - y0, x1 - x0, 1), np.float32) if keep is None else 1 - np.float32(keep[there])[..., None]
        new = frame[there] * (1 - self.alpha[here][..., None] * show) + self.colour[here] * show
        out[there] = np.clip(new + .5, 0, 255).astype(np.uint8)
        return out
