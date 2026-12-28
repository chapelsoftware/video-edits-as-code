"""Draws the example clip: a bear in a blue vest and short grey socks, stepping from foot to foot in the grass.

    python example/make_clip.py        writes example/out/bear.mp4 (3 seconds, 640x360, with sound)

It stands in for a clip you already have. change_socks.py does not import anything from here."""
import os
import subprocess
import sys
import wave

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from clipedit.clip import save  # noqa: E402
from clipedit.draw import Layer, curve  # noqa: E402

W, H, FPS = 640, 360, 24
HOLDS = [3, 3, 3, 2, 3, 3, 4, 3, 3, 2, 3, 3, 3, 3, 2, 3, 3, 4, 3, 3, 2, 3, 3, 5]      # frames per drawing, 72 in all
INK = (38, 44, 62)
FUR, FUR_SHADE, CREAM = (78, 128, 182), (62, 104, 154), (176, 214, 236)
VEST, VEST_SHADE = (176, 128, 74), (148, 104, 58)
SOCK, SOCK_SHADE = (158, 160, 158), (132, 134, 134)
# the right-hand sock when the foot is flat on the ground; the ankle is 0,0. The other sock is its mirror image
SOCK_LINE = np.float64([(-12, -20), (-12, -6), (-14, 6), (-9, 14), (8, 15), (26, 14), (32, 6), (25, -2), (13, -7), (12, -20)])


def oval(x, y, rx, ry, turn=0.0, n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(turn), np.sin(turn)
    px, py = rx * np.cos(t), ry * np.sin(t)
    return np.stack([x + px * c - py * s, y + px * s + py * c], 1)


def pose(d):
    """where everything is in drawing d"""
    a = 2 * np.pi * d / 12
    lift = np.maximum(0, np.array([np.sin(a), -np.sin(a)])) * 13        # left foot, then right foot
    sway = 7 * np.sin(a - .3)
    feet = []
    for side, up in zip((-1, 1), lift):
        turn = -side * up * .022
        c, s = np.cos(turn), np.sin(turn)
        m = np.float64([[side * c, -s], [side * s, c]])
        at = np.float64((320 + side * 30 + sway * up / 26, 296 - up))
        feet.append(SOCK_LINE @ m.T + at)
    return dict(sway=sway, bob=-2.5 * abs(np.sin(a)), feet=feet, wave=.5 * np.sin(a * 2), swing=.35 * np.sin(a), blink=d in (9, 19))


def bear(d):
    """one drawing of the bear"""
    p = pose(d)
    s = Layer((180, 40, 280, 290), scale=8)
    x, y = 320 + p["sway"], p["bob"]

    def shape(points, colour, width=2.4, inside=None):
        m = s.fill(points, colour, inside)
        s.ink(np.vstack([points, points[:1]]), width, INK)
        return m

    def limb(points, width, colour, shade=None):
        q = curve(points, 10)
        s.ink(q, width + 4.6, INK)
        m = s.ink(q, width, colour)
        if shade is not None:
            s.ink(q + (width * .36, 0), width * .4, shade, inside=m)

    for side, foot in zip((-1, 1), p["feet"]):
        top = foot[[0, -1]].mean(0)
        limb([(x + side * 24, 238 + y), ((x + side * 27 + top[0]) / 2 + side * 2, (242 + y + top[1]) / 2), top + (0, 4)], 19, FUR, FUR_SHADE)
        line = curve(foot, 8)
        m = s.fill(line, SOCK)
        s.fill(line + (0, 13), SOCK_SHADE, inside=m)
        s.ink(np.vstack([line, line[:1]]), 2.2, INK)
    # body, vest, tummy
    body = oval(x, 206 + y, 50, 56)
    shape(body, FUR)
    vest = curve([(x - 39, 166 + y), (x - 50, 200 + y), (x - 47, 236 + y), (x, 250 + y), (x + 47, 236 + y), (x + 50, 200 + y), (x + 39, 166 + y), (x, 176 + y)], 10, closed=True)
    m = s.fill(vest, VEST)
    s.fill(curve([(x + 22, 150 + y), (x + 32, 200 + y), (x + 20, 262 + y), (x + 70, 262 + y), (x + 70, 150 + y)], 8), VEST_SHADE, inside=m)
    s.ink(np.vstack([vest, vest[:1]]), 2.4, INK)
    s.ink(curve([(x, 175 + y), (x - 2, 210 + y), (x, 250 + y)]), 1.8, INK, (.4, .8))
    for b in (194, 212, 230):
        shape(oval(x + 8, b + y, 3.2, 3.2), CREAM, 1.3)
    # arms: one waves, the other hangs and swings in front of the vest
    a = p["wave"] - .5
    limb([(x + 43, 178 + y), (x + 72, 168 + y), (x + 72 + 46 * np.sin(a + .75), 168 + y - 46 * np.cos(a + .75))], 19, FUR, FUR_SHADE)
    a = p["swing"]
    limb([(x - 43, 180 + y), (x - 57 + 14 * a, 206 + y), (x - 44 + 40 * a, 230 + y)], 19, FUR, FUR_SHADE)
    # head
    hx, hy = x + p["sway"] * .4, 118 + y
    for side in (-1, 1):
        shape(oval(hx + side * 36, hy - 36, 16, 16), FUR)
        s.fill(oval(hx + side * 36, hy - 35, 8, 8), FUR_SHADE)
    m = s.fill(oval(hx, hy, 54, 47), FUR_SHADE)
    s.fill(oval(hx - 9, hy - 6, 54, 48), FUR, inside=m)
    s.ink(np.vstack([oval(hx, hy, 54, 47)] * 2)[:49], 2.6, INK)
    shape(oval(hx, hy + 17, 23, 17), CREAM, 1.8)
    s.fill(oval(hx, hy + 9, 8, 5.5), INK)
    s.ink(curve([(hx - 9, hy + 20), (hx - 4, hy + 24), (hx, hy + 20), (hx + 4, hy + 24), (hx + 9, hy + 20)]), 1.8, INK, (.4, .4))
    for side in (-1, 1):
        ex, ey = hx + side * 22, hy - 8
        if p["blink"]:
            s.ink(curve([(ex - 7, ey), (ex, ey + 4), (ex + 7, ey)]), 2.2, INK, (.4, .4))
        else:
            s.fill(oval(ex, ey, 4.6, 6.4), INK)
            s.fill(oval(ex - 1.4, ey - 2.4, 1.5, 1.8), (240, 246, 250))
    return s.finish(.45)


def scenery():
    """sky, hills and meadow, with a little paper texture"""
    s = Layer((0, 0, W, H), scale=4)
    s.fill([(-5, -5), (W + 5, -5), (W + 5, H + 5), (-5, H + 5)], (226, 206, 168))
    far = curve([(-20, 210), (90, 168), (210, 200), (330, 176), (470, 206), (580, 170), (670, 196)], 12)
    s.fill(np.vstack([far, [(W + 20, H + 9), (-20, H + 9)]]), (170, 186, 142))
    near = curve([(-20, 262), (150, 246), (330, 256), (500, 244), (670, 260)], 12)
    s.fill(np.vstack([near, [(W + 20, H + 9), (-20, H + 9)]]), (112, 176, 142))
    out = np.zeros((H, W, 3), np.uint8)
    out = s.finish(.6).onto(out).astype(np.float32)
    r = np.random.default_rng(4)
    paper = sum(cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), k) * k * 2.2 for k in (.8, 3, 12))
    return np.clip(out + paper[..., None], 0, 255).astype(np.uint8)


def cloud(x, y, size):
    s = Layer((int(x) - 70, int(y) - 40, 140, 70), scale=4)
    for dx, dy, r in ((-32, 0, 15), (-10, -9, 21), (17, -5, 18), (38, 3, 12)):
        s.fill(oval(x + dx * size, y + dy * size, r * size * 1.2, r * size * .8), (244, 246, 244))
    return s.finish(.8)


def grass():
    """blades in front of the feet"""
    s = Layer((0, 280, W, 80), scale=8)
    r = np.random.default_rng(11)
    for x in np.sort(r.uniform(-5, W + 5, 150)):
        foot, tall, lean = r.uniform(320, 352), r.uniform(14, 32), r.uniform(-7, 7)
        s.ink(curve([(x, foot), (x + lean * .3, foot - tall * .6), (x + lean, foot - tall)]), 3.4, ((58, 128, 84), (70, 146, 98), (50, 112, 76))[r.integers(3)], (1, .2))
    return s.finish(.4)


def tune(path, seconds):
    """a few plucked notes"""
    rate = 44100
    t = np.arange(int(seconds * rate)) / rate
    v = np.zeros(len(t))
    for k, note in enumerate((0, 4, 7, 4, 9, 7, 4, 7, 5, 9, 7, 0)):
        u = t - k * .25
        v += np.where(u >= 0, np.sin(2 * np.pi * 261.63 * 2 ** (note / 12) * u) * np.exp(-np.maximum(u, 0) * 7) * np.clip(u * 200, 0, 1), 0) * .3
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(v, -1, 1) * 32000).astype("<i2").tobytes())


def frames():
    back, front = scenery(), grass()
    out = []
    for d, held in enumerate(HOLDS):
        figure = bear(d)
        for _ in range(held):
            i = len(out)                            # the clouds move on every frame, the bear only with a new drawing
            f = cloud(480 + i * .5, 52, 1.0).onto(cloud(110 + i * .35, 40, .8).onto(back))
            out.append(front.onto(figure.onto(f)))
    return np.array(out)


def make(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    v = frames()
    sound, music = path + ".wav", path + ".m4a"
    try:
        tune(sound, len(v) / FPS)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", sound, "-c:a", "aac", "-b:a", "96k", music], check=True)
        save(v, path, audio=music, fps=FPS)
    finally:
        for p in (sound, music):
            if os.path.exists(p):
                os.unlink(p)
    return path


if __name__ == "__main__":
    out = os.path.join(HERE, "out", "bear.mp4")
    if os.path.exists(out):
        sys.exit(out + " is already there; delete it to make it again")
    print(make(out))
