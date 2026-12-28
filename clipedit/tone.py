"""Changing the colour of something that is already drawn, keeping its lines and shading."""
import numpy as np


def recolour(frame, mask, colour, limits=(0, 1.3)):
    """Paint the masked area in a new colour. Each pixel keeps its lightness compared with the area's
    usual lightness, so shadows stay shadows and ink stays dark."""
    f = frame.astype(np.float32)
    light = f.mean(2)
    sure = mask > .9
    if not sure.any():
        return frame.copy()
    share = np.clip(light / np.median(light[sure]), *limits)
    m = mask[..., None]
    return np.clip(f * (1 - m) + np.float32(colour) * share[..., None] * m + .5, 0, 255).astype(np.uint8)
