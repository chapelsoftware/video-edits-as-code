"""Loading a clip into frames, and saving frames as a new clip."""
import json
import os
import subprocess
import uuid

import numpy as np

# ffprobe's name for the colour matrix -> the name ffmpeg's scale filter wants
MATRIX = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601"}


def probe(path):
    """size, speed, sound and colour tags of a clip"""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)], capture_output=True, text=True)
    if r.returncode:
        raise ValueError("%s cannot be read: %s" % (path, r.stderr.strip()))
    streams = json.loads(r.stdout)["streams"]
    v = next((s for s in streams if s["codec_type"] == "video"), None)
    if v is None:
        raise ValueError("%s has no picture" % path)
    if v["r_frame_rate"] != v["avg_frame_rate"]:
        raise ValueError("%s has an uneven frame rate. Make a steady copy first: ffmpeg -i IN -vf fps=24 -crf 10 OUT" % path)
    if any(d.get("rotation") for d in v.get("side_data_list", [])):
        raise ValueError("%s is stored turned on its side. Make an upright copy first: ffmpeg -i IN -crf 10 OUT" % path)
    known = lambda key: v.get(key) or "unknown"
    return dict(size=(v["width"], v["height"]), fps=v["r_frame_rate"], audio=any(s["codec_type"] == "audio" for s in streams),
                matrix=MATRIX.get(v.get("color_space"), "bt601"), range="pc" if v.get("color_range") == "pc" else "tv",
                tags="range=%s:color_primaries=%s:color_trc=%s:colorspace=%s" % tuple(map(known, ("color_range", "color_primaries", "color_transfer", "color_space"))))


def load(path, threads=4):
    """all frames of a clip, as one array [frame, y, x, blue-green-red]"""
    c = probe(path)
    w, h = c["size"]
    colour = "scale=in_color_matrix=%s:in_range=%s:flags=accurate_rnd+full_chroma_int" % (c["matrix"], c["range"])
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-threads", str(threads), "-i", str(path), "-map", "0:v:0", "-vf", colour,
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    if r.returncode or not r.stdout:
        raise ValueError("%s cannot be read: %s" % (path, r.stderr.decode().strip()))
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w, 3)


def next_version(pattern):
    """'out/walk-v{n}.mp4' -> the first of walk-v1, walk-v2, ... that does not exist yet"""
    n = 1
    while os.path.lexists(str(pattern).format(n=n)):
        n += 1
    return str(pattern).format(n=n)


def save(frames, path, like=None, audio=None, fps=None, crf=12, threads=4):
    """Write frames as an H.264 .mp4. Refuses to replace a file.

    like   the source clip: its speed, colour handling and sound are kept (the sound is copied, not encoded again)
    audio  take the sound from another file instead"""
    path = str(path)
    if os.path.lexists(path):
        raise FileExistsError("%s already exists; save under a new name" % path)
    n, h, w = np.shape(frames)[:3]
    if w % 2 or h % 2:
        raise ValueError("width and height must be even, not %dx%d" % (w, h))
    c = probe(like) if like else dict(size=(w, h), fps="24", audio=False, matrix="bt601", range="tv", tags="range=unknown")
    if c["size"] != (w, h):
        raise ValueError("the frames are %dx%d but %s is %dx%d" % (w, h, like, *c["size"]))
    sound = audio or (like if c["audio"] else None)
    part = os.path.join(os.path.dirname(os.path.abspath(path)), ".%s.mp4" % uuid.uuid4().hex)
    cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (w, h), "-r", str(fps or c["fps"]), "-i", "-"]
    cmd += ["-i", str(sound), "-map", "0:v", "-map", "1:a", "-c:a", "copy"] if sound else []
    cmd += ["-vf", "scale=out_color_matrix=%s:out_range=%s:flags=accurate_rnd+full_chroma_int,format=yuv420p,setparams=%s" % (c["matrix"], c["range"], c["tags"]),
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-g", "1", "-bf", "0",     # every frame a keyframe
            "-threads", str(threads), "-movflags", "+faststart", part]
    try:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for f in frames:
                p.stdin.write(np.ascontiguousarray(f, np.uint8).tobytes())
        except BrokenPipeError:
            pass                       # ffmpeg stopped; its message is read below
        message = p.communicate()[1].decode().strip()
        if p.returncode:
            raise ValueError("ffmpeg could not make %s: %s" % (path, message))
        try:
            os.link(part, path)        # gives the finished file its name only if the name is still free
        except FileExistsError:
            raise
        except OSError:                # a disk without links
            if os.path.lexists(path):
                raise FileExistsError(path)
            os.rename(part, path)
    finally:
        if os.path.exists(part):
            os.unlink(part)
    return path
