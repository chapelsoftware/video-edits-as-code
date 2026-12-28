"""Finding the held drawings: 2D character art usually changes 8 to 12 times a second and repeats in between."""
import cv2
import numpy as np


def crop(frame, box):
    if box is None:
        return frame
    x, y, w, h = box
    return frame[max(0, y):y + h, max(0, x):x + w]


def changes(frames, box=None, tile=16):
    """How much each frame differs from the one before it: the most changed 16-pixel tile, in colour levels.
    Judging by tiles means a blink counts even when nothing else moves."""
    out = [0.0]
    for a, b in zip(frames[:-1], frames[1:]):
        a, b = (cv2.GaussianBlur(np.ascontiguousarray(crop(q, box)), (0, 0), 1.5) for q in (a, b))     # evens out compression noise
        d = cv2.absdiff(a, b).max(2).astype(np.float32)
        size = (max(1, d.shape[1] // tile), max(1, d.shape[0] // tile))
        out.append(float(cv2.resize(d, size, interpolation=cv2.INTER_AREA).max()))
    return np.array(out)


def find_holds(frames, box=None, threshold=4.0):
    """[(first frame, frame after the last), ...], one pair per drawing.

    box        x, y, width, height around the character, away from anything that moves on every frame
    threshold  changes smaller than this are compression noise. Look at changes() if the result seems wrong"""
    starts = [0] + [i for i, c in enumerate(changes(frames, box)) if c > threshold]
    return list(zip(starts, starts[1:] + [len(frames)]))
