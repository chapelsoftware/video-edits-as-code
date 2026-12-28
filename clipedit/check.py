"""Numbers that say what an edit changed. They find mistakes; they do not replace looking at every drawing."""
import cv2
import numpy as np


def changed(old, new, tolerance=10):
    """Mask of real change between two versions of a frame. Differences up to `tolerance` colour levels, averaged over
    3x3 pixels, are taken for compression. Use 0 for frames that were never encoded."""
    d = cv2.absdiff(np.ascontiguousarray(old), np.ascontiguousarray(new))
    return (cv2.blur(d, (3, 3)) if tolerance else d).max(2) > tolerance


def box_of(mask):
    """x, y, width, height of what a mask covers, or None"""
    if not mask.any():
        return None
    y, x = np.nonzero(mask)
    return int(x.min()), int(y.min()), int(np.ptp(x)) + 1, int(np.ptp(y)) + 1


def compare(old, new, allow=(), tolerance=10, flicker_limit=1.5):
    """Compare two versions of a clip.

    allow  boxes (x, y, width, height) where change is expected
    Returns a dictionary:
      changed   {frame: (box, pixels)}
      outside   {frame: (box, pixels)} for change outside every allowed box; empty if no box is given
      flicker   [(extra, frame)]: frames that differ from the one before by more than they did in the old clip,
                measured in colour levels where the edit is"""
    if old.shape != new.shape:
        raise ValueError("the clips differ in length or size: %s and %s" % (old.shape, new.shape))
    ok = np.zeros(old.shape[1:3], bool)
    for x, y, w, h in allow:
        ok[max(0, y):y + h, max(0, x):x + w] = True
    out = dict(changed={}, outside={}, flicker=[])
    before = None
    for i in range(len(old)):
        m = changed(old[i], new[i], tolerance)
        if m.any():
            out["changed"][i] = box_of(m), int(m.sum())
        bad = m & ~ok
        if len(allow) and bad.any():
            out["outside"][i] = box_of(bad), int(bad.sum())
        if i:
            at = m | before
            if at.any():
                step = lambda v: float(cv2.absdiff(np.ascontiguousarray(v[i]), np.ascontiguousarray(v[i - 1])).max(2)[at].mean())
                extra = step(new) - step(old)
                if extra > flicker_limit:
                    out["flicker"].append((round(extra, 1), i))
        before = m
    out["flicker"].sort(reverse=True)
    return out


def flicker_in_holds(result, holds):
    """Of the frames compare() lists, those inside a hold. There the picture should stand still, so each is a mistake.
    At the first frame of a drawing some extra change is normal: the new thing moves too."""
    starts = {a for a, _ in holds}
    return [(extra, i) for extra, i in result["flicker"] if i not in starts]
