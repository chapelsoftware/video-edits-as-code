"""Masks: float pictures from 0 (no) to 1 (yes) that say where an edit may go, or what must stay in front of it."""
import cv2
import numpy as np


def _disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def near_colour(frame, colour, reach=40):
    """pixels close to a colour (blue, green, red); the edge is gradual"""
    d = np.sqrt(((frame.astype(np.float32) - np.float32(colour)) ** 2).sum(2))
    return np.clip(1.5 - d / reach, 0, 1)


def stronger(frame, a, b, none=1.35, full=1.5):
    """Pixels where channel a is that many times stronger than channel b (0 blue, 1 green, 2 red). Unlike near_colour()
    it also finds thin slivers whose colour is mixed with the ink beside them."""
    f = frame.astype(np.float32) + 1
    return np.clip((f[..., a] / f[..., b] - none) / (full - none), 0, 1)


def darker(frame, level):
    """pixels whose lightness (the mean of the three channels) is under a level"""
    return (frame.mean(2) < level).astype(np.float32)


def polygon(shape, points):
    """inside an outline; shape is frame.shape"""
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(points, float) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255


def grow(mask, r):
    """wider by r pixels, or narrower if r is negative"""
    return cv2.dilate(mask, _disc(r)) if r > 0 else cv2.erode(mask, _disc(-r)) if r < 0 else mask


def drop_thin(mask, r):
    """without specks and threads thinner than about 2r pixels, such as the blurred rim of an ink line"""
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _disc(r))


def soften(mask, r=.6):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), r)


def inside_ink(frame, seeds, ink=95):
    """The painted areas around the seed points, up to the ink lines that enclose them. Ink is anything darker than `ink`.
    If the area spills out, the line has a gap: draw across it on a copy of the frame first, or use between()."""
    light = (frame.mean(2) >= ink).astype(np.uint8)
    _, part = cv2.connectedComponents(light, connectivity=4)
    ids = {part[int(round(y)), int(round(x))] for x, y in seeds} - {0}
    return np.isin(part, list(ids)).astype(np.float32)


def between(frame, inside, outside):
    """Cut a figure out along its ink line, even where the line has gaps. `inside` and `outside` are masks of what
    certainly belongs to each side; both spread until they meet on the darkest line between them."""
    dark = cv2.morphologyEx(frame.min(2), cv2.MORPH_BLACKHAT, _disc(5)).astype(np.float32)
    hill = np.clip(dark * 5, 0, 255).astype(np.uint8)
    seeds = np.zeros(frame.shape[:2], np.int32)
    seeds[outside > .5] = 2
    seeds[inside > .5] = 1
    cv2.watershed(cv2.merge([hill] * 3), seeds)
    m = (seeds == 1).astype(np.uint8)
    m[[0, -1]], m[:, [0, -1]] = m[[1, -2]], m[:, [1, -2]]      # watershed leaves the picture's rim undecided
    return m.astype(np.float32)


def agree(masks):
    """What most masks of the same thing say. For a figure that hardly moves, make a mask for each neighbouring
    drawing and combine them: an outline that jumps in one drawing is outvoted."""
    return np.median(np.float32(masks), axis=0)
