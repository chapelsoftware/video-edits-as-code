"""python -m clipedit info|holds|grid|sheet|compare ...   (add --help for the options)"""
import argparse
import sys

import cv2

from .check import compare, flicker_in_holds
from .clip import load, probe
from .holds import changes, find_holds
from .sheets import contact_sheet, grid


def box(text):
    b = tuple(int(v) for v in text.split(","))
    if len(b) != 4 or min(b[2:]) < 1:
        raise argparse.ArgumentTypeError("write X,Y,WIDTH,HEIGHT")
    return b


def write(path, picture):
    if not cv2.imwrite(path, picture):
        sys.exit("cannot write " + path)
    print(path)


def main():
    p = argparse.ArgumentParser(prog="python -m clipedit")
    sub = p.add_subparsers(dest="do", required=True)
    add = lambda name, text: sub.add_parser(name, help=text, description=text)
    a = add("info", "size, speed, length and sound")
    a.add_argument("clip")
    a = add("holds", "list the drawings and the frames each one is held for")
    a.add_argument("clip")
    a.add_argument("--box", type=box, help="around the character: X,Y,WIDTH,HEIGHT")
    a.add_argument("--threshold", type=float, default=4.0)
    a.add_argument("--changes", action="store_true", help="also print how much every frame changes")
    a = add("grid", "enlarge part of a frame with a coordinate grid on it")
    a.add_argument("clip")
    a.add_argument("--frame", type=int, required=True)
    a.add_argument("--box", type=box, required=True)
    a.add_argument("--zoom", type=int, default=8)
    a.add_argument("--step", type=int, default=10)
    a.add_argument("--out", required=True)
    a = add("sheet", "the same area of every drawing, enlarged and numbered")
    a.add_argument("clip")
    a.add_argument("--box", type=box, required=True)
    a.add_argument("--threshold", type=float, default=4.0)
    a.add_argument("--every-frame", action="store_true")
    a.add_argument("--zoom", type=int, default=3)
    a.add_argument("--columns", type=int, default=6)
    a.add_argument("--out", required=True)
    a = add("compare", "what differs between two versions; exit code 3 if there is flicker or change where none is allowed")
    a.add_argument("old")
    a.add_argument("new")
    a.add_argument("--allow", type=box, action="append", default=[], help="where change is expected; may be repeated")
    a.add_argument("--box", type=box, help="around the character, for finding the drawings")
    a.add_argument("--threshold", type=float, default=4.0)
    a = p.parse_args()
    cv2.setNumThreads(4)
    try:
        return run(a)
    except (ValueError, OSError) as e:
        sys.exit("clipedit: %s" % e)


def run(a):
    if a.do == "info":
        c = probe(a.clip)
        print("%dx%d, %s frames a second, %d frames, %s" % (*c["size"], c["fps"].removesuffix("/1"), len(load(a.clip)), "with sound" if c["audio"] else "no sound"))
        return 0
    if a.do == "compare":
        old, new = load(a.old), load(a.new)
        r = compare(old, new, a.allow)
        inside = flicker_in_holds(r, find_holds(old, a.box, a.threshold))
        print("changed: %d of %d frames" % (len(r["changed"]), len(old)))
        for i, (b, n) in r["outside"].items():
            print("frame %d changed outside the allowed area: box %s, %d pixels" % (i, b, n))
        for extra, i in inside:
            print("frame %d flickers inside a hold: %.1f levels more than before" % (i, extra))
        if not (r["outside"] or inside):
            print("no flicker inside holds" + (", nothing changed outside the allowed area" if a.allow else ""))
        return 3 if r["outside"] or inside else 0
    v = load(a.clip)
    if a.do == "holds":
        h = find_holds(v, a.box, a.threshold)
        print("%d drawings in %d frames" % (len(h), len(v)))
        print("  ".join("%d-%d" % (s, e - 1) for s, e in h))
        if a.changes:
            print("change at each frame:\n" + "  ".join("%d:%.1f" % q for q in enumerate(changes(v, a.box))))
    elif a.do == "grid":
        if not 0 <= a.frame < len(v):
            raise ValueError("the clip has frames 0 to %d" % (len(v) - 1))
        write(a.out, grid(v[a.frame], a.box, a.zoom, a.step))
    else:
        n = range(len(v)) if a.every_frame else [s for s, _ in find_holds(v, a.box, a.threshold)]
        write(a.out, contact_sheet(v, n, a.box, a.zoom, a.columns))
    return 0


if __name__ == "__main__":
    sys.exit(main())
