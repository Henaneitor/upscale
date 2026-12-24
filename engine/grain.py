"""Film grain, to give back the texture that denoising and upscaling take away.

Unlike digital noise, it has a size of its own, has no color, and fades out towards
black and white, as it does on film.

Reflet draws the same grain while it is being adjusted, in its src/grain.rs: they must match.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

SIZES = range(1, 9)
SIDE = 2048  # Of the texture, which repeats without a visible seam.
STRONGEST = 0.06  # Deviation in the midtones, of the whole range, at 100.
ROWS = 128

pool = ThreadPoolExecutor()


@lru_cache(maxsize=1)
def _noise():
    noise = np.random.default_rng(1).standard_normal((SIDE, SIDE), np.float32)
    x, y = np.fft.rfftfreq(SIDE), np.fft.fftfreq(SIDE)
    distance = (x[None, :] ** 2 + y[:, None] ** 2).astype(np.float32)
    return np.fft.rfft2(noise), distance


def texture(side, size):
    """The grain as bytes: 128 is none, and every 32 a standard deviation.

    `size` goes from 1 to 8 and is relative to the picture, whose long side is `side`, as if
    it were a frame of film: it looks the same at any resolution.
    """
    radius = max(0.5, (0.45 + 0.11 * size) * side / 3840)
    noise, distance = _noise()

    def soft(size):
        return size * np.exp(-2 * (math.pi * size) ** 2 * distance)

    # Grains of one size look mechanical: some of them clump together.
    spectrum = noise * (soft(radius) + 0.25 * soft(2 * radius))
    spectrum[0, 0] = 0
    grain = np.fft.irfft2(spectrum, (SIDE, SIDE))
    return np.clip(np.rint(128 + 32 * grain / grain.std()), 0, 255).astype(np.uint8)


def textures(side):
    """The texture of every size."""
    _noise()
    return pool.map(lambda size: texture(side, size), SIZES)


def add_grain(source, amount, size, shift):
    """Return the pixels, (height, width, 3 or 4) bytes, with grain on them.

    `amount` goes from 0 to 100, and `shift` is where in the texture the picture starts.
    """
    height, width = source.shape[:2]
    grain = (texture(max(height, width), size).astype(np.float32) - 128) / 32
    tone = np.arange(256, dtype=np.float32) / 255
    strength = amount / 100 * STRONGEST * 255 * np.sqrt(4 * tone * (1 - tone))
    columns = (np.arange(width) + shift[0]) % SIDE
    result = source.copy()

    def rows(top):
        pixels = source[top : top + ROWS]
        red, green, blue = (pixels[..., i].astype(np.uint16) for i in range(3))
        light = (54 * red + 183 * green + 19 * blue) >> 8
        lines = (np.arange(top, top + len(pixels)) + shift[1]) % SIDE
        change = grain[lines][:, columns] * strength[light]
        result[top : top + ROWS, :, :3] = np.clip(np.rint(pixels[..., :3] + change[..., None]), 0, 255)

    list(pool.map(rows, range(0, height, ROWS)))
    return result
