"""Gives the bear tall red striped socks and a plum vest.

    python example/make_clip.py        first, to have a clip to work on
    python example/change_socks.py     writes example/out/bear-socks-v1.mp4 (then v2, v3, ...) and pictures to check

It knows nothing about how the clip was drawn. Every coordinate below was read off a grid sheet."""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from clipedit import masks  # noqa: E402
from clipedit.check import compare, flicker_in_holds  # noqa: E402
from clipedit.clip import load, next_version, save  # noqa: E402
from clipedit.draw import Layer, around, curve  # noqa: E402
from clipedit.holds import find_holds  # noqa: E402
from clipedit.sheets import contact_sheet, cut, label, mark, tile  # noqa: E402
from clipedit.tone import recolour  # noqa: E402
from clipedit.track import fit, follow, move  # noqa: E402

OUT = os.path.join(HERE, "out")
BEAR = (185, 60, 270, 250)          # around the bear, clear of the clouds, which move on every frame
FEET = (232, 246, 176, 74)          # what the foot sheets show

# The middle of the ink line around each sock in frame 0. Both start at the outer top corner and go round by the toe.
LEFT = [(278, 276.3), (278, 285.5), (275.5, 290.2), (265, 293.5), (258, 302), (264, 310), (282, 311), (299.5, 310), (304, 301.5), (302, 290), (302, 276.3)]
RIGHT = [(362, 276.3), (362, 285.5), (364.5, 290.2), (375, 293.5), (382, 302), (376, 310), (358, 311), (340.5, 310), (336, 301.5), (338, 290), (338, 276.3)]
# Following from frame 0 alone lost the toe where a foot is highest: the feet sheet showed the old sock behind the new one
# in frames 9, 27, 43 and 61. So the points were read again there. Frame 43 repeats the drawing of 9, and 61 that of 27.
LEFT_UP = [(286.8, 261), (284.6, 269.8), (281, 273.3), (270, 273.7), (260.8, 281), (265, 289.8), (282, 295.3), (299.8, 298.4), (305.8, 291), (306.8, 280), (310.3, 266.8)]
RIGHT_UP = [(353.2, 261), (355.4, 269.8), (359, 273.3), (370, 273.7), (379.2, 281), (375, 289.8), (358, 295.3), (340.2, 298.4), (334.2, 291), (333.2, 280), (329.7, 266.8)]
# In frames 17, 35 and 53 both feet are down again, exactly as in frame 0.
ANCHORS = {"left": {0: LEFT, 9: LEFT_UP, 17: LEFT, 35: LEFT, 43: LEFT_UP, 53: LEFT},
           "right": {0: RIGHT, 17: RIGHT, 27: RIGHT_UP, 35: RIGHT, 53: RIGHT, 61: RIGHT_UP}}

INK = (38, 44, 62)                  # sampled from the bear's own lines, not black
RED, CREAM = (62, 62, 188), (204, 224, 238)
PLUM = (124, 72, 134)
GRASS = [(58, 128, 84), (70, 146, 98), (50, 112, 76)]


def sock(line, m):
    """One new sock. It is designed on frame 0, where `line` was read, and carried to another drawing by m."""
    line = np.float64(line)
    toe = np.sign(line[4, 0] - line[0, 0])                       # which way the foot points
    front, heel, middle = line[4, 0], line[8, 0], line[[0, -1], 0].mean()
    top = line[[0, -1]] + [(toe * .6, -11), (-toe * .6, -11)]    # the new cuff reaches 11 pixels higher
    outline = np.vstack([top[:1], curve(line, 8), top[1:]])
    at = lambda points: move(m, points)
    band = lambda y: curve([(middle - 16, y - .8), (middle, y + .8), (middle + 16, y - .8)], 8)      # bends round the leg

    s = Layer(around(at(outline)))
    whole = s.fill(at(outline), RED)
    for y in (278, 286.5):
        s.fill(at(np.vstack([band(y), band(y + 4)[::-1]])), CREAM, inside=whole)
    s.fill(at(curve([(front + toe * 4, 288), (front - toe * 7, 293), (front - toe * 9, 302), (front - toe * 6, 315), (front + toe * 4, 315)], 8)), CREAM, inside=whole)
    s.fill(at(np.vstack([top + [(toe * 3, -3), (-toe * 3, -3)], band(271)[::int(toe)]])), CREAM, inside=whole)
    # one flat shadow along the sole and up the back
    s.shade(at(np.vstack([curve([(front, 308), (front - toe * 16, 306), (heel + toe * 10, 302), (heel + toe * 9, 284), (heel + toe * 9, 260)], 8),
                          [(heel - toe * 9, 260), (heel - toe * 9, 318), (front, 318)]])), .8, inside=whole)
    s.ink(at(band(271)), 1.4, INK, inside=whole)
    s.ink(at(np.vstack([outline, outline[:1]])), 2.4, INK)
    return s.finish(.45)


def main():
    cv2.setNumThreads(4)
    source = os.path.join(OUT, "bear.mp4")
    if not os.path.exists(source):
        sys.exit("run example/make_clip.py first")
    old = load(source)
    holds = find_holds(old, BEAR)
    starts = [a for a, _ in holds]
    print("%d drawings in %d frames" % (len(holds), len(old)))

    # follow each sock from drawing to drawing, then reduce its points to one steady movement of the whole foot
    feet = {}
    for name, line in (("left", LEFT), ("right", RIGHT)):
        points, _ = follow(old, starts, ANCHORS[name])
        feet[name] = {i: fit(line, points[i]) for i in starts}
        off = {i: float(np.median(np.hypot(*(move(feet[name][i], line) - points[i]).T))) for i in starts}
        worst = max(off, key=off.get)
        print("%s foot: points agree to %.2f pixels (worst drawing: frame %d)" % (name, off[worst], worst))

    # every drawing is worked out once and laid on all the frames it is held for
    new = old.copy()
    for a, b in holds:
        f = old[a]
        grass = np.max([masks.near_colour(f, c, 30) for c in GRASS], axis=0)       # stays in front
        grass = masks.soften(masks.drop_thin(grass, 1), .4)               # ink blurred into the meadow looks like grass too
        blue = masks.stronger(f, 0, 2) * masks.darker(f, 145) * masks.polygon(f.shape, [(240, 150), (400, 150), (400, 262), (240, 262)])
        vest = masks.soften(masks.grow(blue, 1), .5)                      # one pixel into the ink, so no blue rim is left
        socks = [sock(line, feet[name][a]) for name, line in (("left", LEFT), ("right", RIGHT))]
        for i in range(a, b):
            g = recolour(old[i], vest, PLUM)
            for s in socks:
                g = s.onto(g, keep=grass)
            new[i] = g

    out = save(new, next_version(os.path.join(OUT, "bear-socks-v{n}.mp4")), like=source)
    print("saved", os.path.relpath(out))

    # pictures: where the points went, every drawing enlarged, and before beside after
    followed = [label(mark(cut(old[i], FEET, 4), np.vstack([move(feet["left"][i], LEFT), move(feet["right"][i], RIGHT)]), FEET, 4), i) for i in starts]
    final = load(out)                      # look at the saved clip, not at the frames in memory
    middle = starts[4]
    for name, picture in (("points.png", tile(followed, 4)), ("feet.png", contact_sheet(final, starts, FEET, 4, 4)),
                          ("bear.png", contact_sheet(final, starts, (185, 60, 270, 260), 2, 6)),
                          ("before.png", old[middle]), ("after.png", final[middle]),
                          ("before-after.png", np.hstack([cut(v[middle], (185, 60, 270, 260), 3) for v in (old, final)]))):
        cv2.imwrite(os.path.join(OUT, name), picture)
        print("wrote", os.path.relpath(os.path.join(OUT, name)))

    # numbers, also from the saved clip
    r = compare(old, final, allow=[(248, 255, 144, 62), (240, 150, 160, 112)])
    still = flicker_in_holds(r, holds)
    print("changed frames: %d of %d" % (len(r["changed"]), len(old)))
    print("changed outside the socks and vest:", r["outside"] or "nothing")
    print("flicker inside holds:", still or "none")
    return 1 if r["outside"] or still else 0


if __name__ == "__main__":
    sys.exit(main())
