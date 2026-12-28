"""python -m unittest discover -s tests"""
import contextlib
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "example")]
import change_socks  # noqa: E402
import make_clip  # noqa: E402
from clipedit import masks  # noqa: E402
from clipedit.check import compare, flicker_in_holds  # noqa: E402
from clipedit.clip import load, next_version, save  # noqa: E402
from clipedit.draw import Layer, curve  # noqa: E402
from clipedit.holds import find_holds  # noqa: E402
from clipedit.sheets import contact_sheet, grid  # noqa: E402
from clipedit.tone import recolour  # noqa: E402
from clipedit.track import fit, follow, move  # noqa: E402


def ffprobe(path, *what):
    return subprocess.run(["ffprobe", "-v", "error", *what, "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.split()


class Example(unittest.TestCase):
    """the example clip and its edit, from nothing"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.path = make_clip.make(os.path.join(cls.tmp.name, "bear.mp4"))
        cls.clip = load(cls.path)
        cls.starts = [int(v) for v in np.cumsum([0] + make_clip.HOLDS[:-1])]

    def test_finds_every_drawing(self):
        self.assertEqual([a for a, _ in find_holds(self.clip, change_socks.BEAR)], self.starts)

    def test_points_land_on_the_drawn_feet(self):
        # only the test knows how the clip was drawn. 2 pixels for the worst point, reading error included
        first = make_clip.pose(0)["feet"]
        for side, name, line in ((0, "left", change_socks.LEFT), (1, "right", change_socks.RIGHT)):
            points, _ = follow(self.clip, self.starts, change_socks.ANCHORS[name])
            for d, i in enumerate(self.starts):
                true = move(fit(first[side], make_clip.pose(d)["feet"][side]), line)
                off = np.hypot(*(move(fit(line, points[i]), line) - true).T).max()
                self.assertLess(off, 2, "%s foot, frame %d" % (name, i))

    def test_edit_runs_and_passes_its_own_checks(self):
        read = lambda: pathlib.Path(self.path).read_bytes()
        before = read()
        change_socks.OUT = self.tmp.name
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(change_socks.main(), 0, said.getvalue())
            self.assertEqual(change_socks.main(), 0)
        one, two = (os.path.join(self.tmp.name, "bear-socks-v%d.mp4" % n) for n in (1, 2))
        self.assertTrue(os.path.exists(two))                                  # a second run makes a second version
        self.assertEqual(read(), before)                # the source is untouched
        self.assertEqual(set(f[0] for f in ffprobe(one, "-select_streams", "v", "-show_entries", "packet=flags")), {"K"})
        sound = [ffprobe(p, "-select_streams", "a", "-show_packets", "-show_entries", "packet=data_hash", "-show_data_hash", "md5") for p in (self.path, one)]
        self.assertTrue(sound[0])
        self.assertEqual(*sound)                                              # the sound is the same, byte for byte

    def test_compare_catches_mistakes(self):
        holds = find_holds(self.clip, change_socks.BEAR)
        bad = self.clip.copy()
        bad[18, 200:220, 300:330] = 0                                         # one frame in the middle of a hold
        r = compare(self.clip, bad, allow=[(290, 190, 50, 40)])
        self.assertEqual(sorted(i for _, i in flicker_in_holds(r, holds)), [18, 19])
        self.assertFalse(r["outside"])
        self.assertEqual(list(compare(self.clip, bad, allow=[(0, 0, 50, 50)])["outside"]), [18])

    def test_command_line(self):
        run = lambda *a: subprocess.run([sys.executable, "-m", "clipedit", *a], cwd=ROOT, capture_output=True, text=True)
        self.assertIn("640x360, 24 frames a second, 72 frames, with sound", run("info", self.path).stdout)
        self.assertIn("24 drawings", run("holds", self.path, "--box", "185,60,270,250").stdout)
        for name, *more in (("grid", "--frame", "9"), ("sheet",)):
            out = os.path.join(self.tmp.name, name + ".png")
            self.assertEqual(run(name, self.path, "--box", "185,60,270,250", "--zoom", "2", "--out", out, *more).returncode, 0)
            self.assertIsNotNone(cv2.imread(out))
        self.assertEqual(run("compare", self.path, self.path).returncode, 0)
        self.assertIn("clipedit:", run("info", "missing.mp4").stderr)


class Clips(unittest.TestCase):
    def test_never_overwrites_and_keeps_colours(self):
        with tempfile.TemporaryDirectory() as d:
            colours = np.uint8([(40, 40, 200), (200, 120, 40), (60, 170, 80), (128, 128, 128)])
            f = np.repeat(np.repeat(colours[None], 64, 0), 32, 1)
            out = save([f] * 3, next_version(d + "/a-v{n}.mp4"))
            self.assertEqual(os.path.basename(next_version(d + "/a-v{n}.mp4")), "a-v2.mp4")
            with self.assertRaises(FileExistsError):
                save([f], out)
            self.assertEqual(os.listdir(d), ["a-v1.mp4"])
            self.assertLess(np.abs(load(out)[1][32, 16::32].astype(int) - colours).max(), 4)
            # a clip tagged BT.709 comes back with the same colours and the same tag
            hd = d + "/hd.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-vf", "scale=in_color_matrix=bt601:out_color_matrix=bt709,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                            "-c:v", "libx264", "-crf", "8", hd], check=True)
            again = save(load(hd), d + "/hd-v1.mp4", like=hd)
            self.assertLess(np.abs(load(again)[1][32, 16::32].astype(int) - colours).max(), 5)
            self.assertEqual(ffprobe(again, "-select_streams", "v", "-show_entries", "stream=color_space"), ["bt709"])


class Drawing(unittest.TestCase):
    def test_curve_goes_through_its_points(self):
        p = np.float64([(0, 0), (10, 5), (20, 0), (25, 12)])
        np.testing.assert_allclose(curve(p, 6)[::6], p, atol=1e-9)
        np.testing.assert_allclose(curve(p, 6, closed=True)[::6], p, atol=1e-9)

    def test_shapes_land_where_the_grid_says(self):
        s = Layer((10, 5, 40, 30))
        s.fill([(19.5, 9.5), (29.5, 9.5), (29.5, 19.5), (19.5, 19.5)], (10, 20, 200))     # exactly pixels 20-29, 10-19
        f = s.finish(0).onto(np.zeros((60, 80, 3), np.uint8))
        y, x = np.nonzero(f[..., 2] > 100)
        self.assertEqual((x.min(), x.max(), y.min(), y.max()), (20, 29, 10, 19))
        self.assertEqual(f[15, 25].tolist(), [10, 20, 200])

    def test_patch_may_hang_over_the_edge_and_respects_keep(self):
        s = Layer((-10, -10, 30, 30))
        s.fill([(-9, -9), (15, -9), (15, 15), (-9, 15)], (255, 255, 255))
        keep = np.zeros((40, 40), np.float32)
        keep[:, :5] = 1
        f = s.finish().onto(np.zeros((40, 40, 3), np.uint8), keep)
        self.assertEqual((f[5, 2, 0], f[5, 8, 0], f[30, 30, 0]), (0, 255, 0))

    def test_taper(self):
        s = Layer((0, 0, 60, 20))
        s.ink([(5, 10), (55, 10)], 4, (1, 1, 1), (.25, .25))
        a = s.finish(0).alpha.sum(0)
        self.assertGreater(a[30], 3.5)
        self.assertLess(a[6], 2)


class Masks(unittest.TestCase):
    def setUp(self):
        self.f = np.full((80, 80, 3), 200, np.uint8)
        cv2.circle(self.f, (40, 40), 20, (40, 40, 60), 3)

    def test_inside_ink(self):
        m = masks.inside_ink(self.f, [(40, 40)])
        self.assertEqual((m[40, 40], m[40, 20], m[5, 5]), (1, 0, 0))

    def test_between_closes_a_gap(self):
        self.f[38:43, 55:66] = 200                                            # a gap in the line
        inside, outside = np.zeros((2, 80, 80), np.float32)
        cv2.circle(inside, (40, 40), 12, 1, -1)
        outside[:] = 1
        cv2.circle(outside, (40, 40), 28, 0, -1)
        self.assertEqual(masks.inside_ink(self.f, [(40, 40)])[5, 5], 1)       # a plain fill runs out through it
        m = masks.between(self.f, inside, outside)
        y, x = np.mgrid[:80, :80]
        r = np.hypot(x - 40, y - 40)
        self.assertEqual((m[r < 17].min(), m[r > 24].max()), (1, 0))          # they meet on the line, and near it in the gap

    def test_agree(self):
        a, b = np.ones((4, 4)), np.zeros((4, 4))
        self.assertEqual(masks.agree([a, b, a]).min(), 1)

    def test_recolour_keeps_ink_dark(self):
        m = np.ones((80, 80), np.float32)
        f = recolour(self.f, m, (120, 60, 130))
        self.assertEqual(f[40, 40].tolist(), [120, 60, 130])
        self.assertLess(f[40, 20].mean(), 40)


class Sheets(unittest.TestCase):
    def test_sizes(self):
        v = np.zeros((5, 40, 60, 3), np.uint8)
        self.assertEqual(contact_sheet(v, range(5), (50, 30, 20, 20), 2, 3).shape, (80, 120, 3))     # box hangs over the edge
        self.assertEqual(grid(v[0], (10, 10, 20, 15), 8, 5).shape, (120, 160, 3))


if __name__ == "__main__":
    unittest.main()
