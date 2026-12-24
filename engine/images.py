"""Reading and saving images."""

import io
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageCms, ImageOps

FORMATS = {"png": "PNG", "jpeg": "JPEG", "webp": "WebP"}
SUFFIXES = {"png": ".png", "jpeg": ".jpg", "webp": ".webp"}


def read(path):
    """Return the image upright and in sRGB, as RGB or RGBA."""
    with Image.open(path) as opened:
        if getattr(opened, "is_animated", False):
            raise ValueError("animated images are not supported")
        image = ImageOps.exif_transpose(opened)
        image.load()
    profile = image.info.get("icc_profile")
    alpha = image.convert("RGBA").getchannel("A") if image.has_transparency_data else None
    color = _to_srgb(image, profile) if profile else image.convert("RGB")
    color.info.clear()
    if alpha:
        color.putalpha(alpha)
    return color


def _to_srgb(image, profile):
    if image.mode in ("LA", "La"):
        image = image.convert("L")
    elif image.mode not in ("RGB", "CMYK", "L"):
        image = image.convert("RGB")
    try:
        return ImageCms.profileToProfile(
            image,
            ImageCms.ImageCmsProfile(io.BytesIO(profile)),
            ImageCms.createProfile("sRGB"),
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            outputMode="RGB",
        )
    except ImageCms.PyCMSError:
        return image.convert("RGB")


def _encode(source, target, kind, quality, finish):
    with Image.open(source) as image:
        image = finish(image)
        if kind == "png":
            image.save(target, "PNG")
            return
        if kind == "jpeg" and image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background
        options = {"subsampling": 0} if kind == "jpeg" else {"method": 4}
        image.save(target, FORMATS[kind], quality=quality, **options)


def save(result, folder, stem, kind, quality, target=None, finish=lambda image: image):
    """Save a result and return its path. `finish` gives it the last touch.

    Without an explicit target it never replaces a file: it adds a number.
    """
    folder = target.parent if target else folder
    descriptor, name = tempfile.mkstemp(dir=folder, prefix=".upscale-")
    os.close(descriptor)
    temporary = Path(name)
    try:
        _encode(result, temporary, kind, quality, finish)
        temporary.chmod(0o644)
        if target:
            temporary.replace(target)
            return target
        number = 1
        while True:
            extra = "" if number == 1 else f"-{number}"
            path = folder / f"{stem}_upscaled{extra}{SUFFIXES[kind]}"
            try:
                descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                number += 1
                continue
            os.close(descriptor)
            temporary.replace(path)
            return path
    finally:
        temporary.unlink(missing_ok=True)
