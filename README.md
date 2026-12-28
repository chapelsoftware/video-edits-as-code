# Video edits as code

Changing something in a hand-drawn style animated clip (a sock, a sleeve, the colour of a coat) with a small Python
program that works on the clip's own drawings. Every new line is drawn from coordinates you can read, change and run
again. The rest of the picture stays as it was.

![before and after](docs/before-after.jpg)

This repository has the reusable parts (`clipedit/`), and one complete example: a program draws a short clip of a bear,
and a second program, which knows nothing about the first, gives the bear new socks and recolours the vest.

## Try it

You need Python 3.10 or newer, and `ffmpeg` with `ffprobe` (Debian/Ubuntu: `sudo apt install ffmpeg python3-venv`,
macOS: `brew install ffmpeg`). Run everything from this folder.

```
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

python example/make_clip.py          # draws example/out/bear.mp4, about half a minute
python example/change_socks.py       # writes example/out/bear-socks-v1.mp4 and pictures to check
python -m unittest discover -s tests
```

Open `example/out/before-after.png` first, then `feet.png`, which shows the socks in all 24 drawings. Then read
`example/change_socks.py`: it is the whole edit, and a pattern to copy for your own clip.

## The steps

### 1. Load the frames

```python
from clipedit.clip import load
old = load("shot.mp4")          # old[12] is frame 12; frames count from 0
```

`python -m clipedit info shot.mp4` prints the size, speed and length.

### 2. Find the held drawings

A clip may run at 24 or 30 frames a second, but the character usually changes only 8 to 12 times a second. The frames in
between repeat the drawing. Find the drawings first, so each is edited **once** and the result is laid on every frame
it is held for. Edit each frame separately instead and the new part will shimmer.

```
python -m clipedit holds example/out/bear.mp4 --box 185,60,270,250
```

`--box X,Y,WIDTH,HEIGHT` goes round the character. Leave out whatever moves on every frame (here, the clouds), or every
frame will count as a new drawing. If the list looks wrong, add `--changes` to see how much each frame changes, and set
`--threshold` between the small numbers (compression noise) and the large ones (new drawings).

### 3. Read off points on a grid

```
python -m clipedit grid example/out/bear.mp4 --frame 0 --box 250,265,64,55 --zoom 20 --step 5 --out grid.png
```

![grid](docs/grid.jpg)

The numbers are the clip's own pixels. Read the middle of the ink line, to about half a pixel, and type the points into
your program.

### 4. Follow the points, or mark them again

```python
from clipedit.track import fit, follow, move
points, error = follow(old, starts, {0: LINE})      # starts: the first frame of each drawing
m = fit(LINE, points[24])                           # how the whole foot moved, from frame 0 to frame 24
new_outline = move(m, OUTLINE)                      # the new sock, designed on frame 0, carried along
```

`follow` tracks the points from drawing to drawing. `fit` boils them down to one shift, turn and size change, which is
steadier than the single points. Use it for parts that keep their shape.

Put the followed points on a sheet and look (`points.png` in the example). Where they slide off, read them again on that
drawing and add them as an anchor: `{0: LINE, 9: LINE_UP}`. Between two anchors the points are followed from both sides and
blended. When a part turns away or bends a lot, skip the tracking and mark every drawing by hand. With 20 or 30
drawings that is quick, and more reliable.

### 5. Draw, protect, composite

```python
from clipedit.draw import Layer, around, curve
s = Layer(around(outline))                          # a transparent sheet, 8 times enlarged
whole = s.fill(outline, RED)
s.fill(stripe, CREAM, inside=whole)                 # stays within the sock
s.shade(shadow, .8, inside=whole)                   # one flat, darker tone
s.ink(curve(points), 2.4, INK, taper=(.4, .4))      # a curved line, thinner at the ends
patch = s.finish()                                  # scaled down, slightly softened
for i in range(first, end):                         # every frame of the hold
    new[i] = patch.onto(old[i], keep=grass)         # the grass stays in front
```

`clipedit/masks.py` makes the masks for what must stay in front (hair, hands, skin, grass) or for the area to change:

| function | finds |
| --- | --- |
| `near_colour` | pixels close to a colour |
| `stronger`, `darker` | pixels where one colour channel outweighs another; dark pixels |
| `polygon` | the inside of an outline |
| `inside_ink` | a painted area, up to the ink lines around it |
| `between` | a whole figure, cut out along its ink line even if the line has gaps |
| `agree` | the outline most neighbouring drawings agree on |
| `grow`, `soften`, `drop_thin` | small repairs to a mask |

To change only a colour, `recolour(frame, mask, colour)` from `clipedit/tone.py` keeps the lines and shadows.

### 6. Save a new version

```python
from clipedit.clip import next_version, save
save(new, next_version("shot-socks-v{n}.mp4"), like="shot.mp4")
```

`save` refuses to replace a file. Every frame is a keyframe, so an editor can step through the clip and cut
anywhere. The sound is copied from the source, not encoded again. The files are larger than usual; they are working files.

### 7. Look at every drawing, enlarged

```
python -m clipedit sheet example/out/bear-socks-v1.mp4 --box 232,246,176,74 --zoom 4 --columns 4 --out sheet.png
```

![drawings](docs/drawings.jpg)

Not a sample: all of them. Then play the clip at normal speed.

### 8. Check the numbers

```
python -m clipedit compare example/out/bear.mp4 example/out/bear-socks-v1.mp4 --box 185,60,270,250 --allow 248,255,144,62 --allow 240,150,160,112
```

This reports change outside the areas you meant to touch, and flicker inside holds, where the picture should stand
still. It ends with exit code 3 if it finds either. It cannot tell whether the drawing is any good; step 7 is for that.

## Lessons learned

**Judging**

- One good frame proves nothing. Edits fail where the character turns, bends, or passes behind something, so look there first.
- Look at the saved clip, not at the frames in memory.
- Check numbers and eyes both. In the example, the first version passed every numeric check while the old sock was still
  showing behind the new one in four drawings. The sheet showed it at once.

**Points**

- Tracking drifts most where the movement changes direction. Put anchors there.
- Animation reuses drawings. Points read on one drawing fit its repeats exactly.
- Smooth the points of something that jitters, but never where it touches something else: a foot on the ground stays put.

**Matching the drawing**

- Sample the ink colour from the clip. It is hardly ever black.
- Match the line width and the softness too. A line that is too sharp looks pasted on, even in the right place.
- Use flat tones, one light and one shadow, if that is how the clip is painted. Gradients give an edit away.
- Small things need less detail. What reads well enlarged can be noise at normal size.
- If the clip has a good drawing of the same thing in another frame, copy that instead of drawing a new one.

**Masks**

- Ink lines are the natural border. Let a new colour reach about one pixel into the line, or a rim of the old one is left.
- Thin slivers mix with the ink beside them, so their colour is not the colour you sampled. Comparing channels (`stronger`) finds
  them where `near_colour` does not.
- The blurred rim of a line can look like something else. In the example, dark ink blurred into the meadow passed for grass until
  `drop_thin` removed it.

**Files**

- Always start again from the original clip, not from your last version. Otherwise each round adds compression damage.
- Decode and encode with the same colour matrix (BT.601 or BT.709), or the whole picture shifts slightly. `load` and `save`
  take care of it.
- Keep old versions. You will want to go back.

## What it does not do

- It holds the whole clip in memory: 300 frames take about 0.8 GB at 1280x720 and 1.9 GB at 1920x1080. Work on one shot at a time.
- 8-bit pictures only, with a steady frame rate. `load` refuses uneven or sideways clips and says how to convert them.
- `follow` is for small movements between drawings. It loses fast ones; mark those by hand.
- A character that crosses the picture needs a box that moves along: `contact_sheet` accepts a function, the commands do not.
- The output is always H.264 in an .mp4 file.

## Files

```
clipedit/clip.py     load, save, version numbers        clipedit/masks.py    what to change, what to protect
clipedit/holds.py    find the held drawings             clipedit/tone.py     recolour
clipedit/sheets.py   grids and contact sheets           clipedit/check.py    what changed, flicker
clipedit/track.py    follow points, fit a movement      clipedit/__main__.py the commands
clipedit/draw.py     curves, fills, ink lines           example/, tests/
```

## Licence

MIT, see [LICENSE](LICENSE).
