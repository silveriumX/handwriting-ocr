"""Color-preserving image preprocessing for handwritten pages and spreads."""
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

STRIP_RANGES = ((0, 0.44), (0.28, 0.72), (0.56, 1.0))


def load_image(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((3200, 3200), Image.Resampling.LANCZOS)
    return image


def spread_seam(image):
    """Find a central fold when there is paper on both sides of it."""
    width, height = image.size
    aspect = width / height
    if aspect < 1.15:
        return None
    gray = np.asarray(image.convert("L").resize((240, 160)), dtype=float)
    paper = gray[28:140]
    left = np.percentile(paper[:, 22:104], 75)
    right = np.percentile(paper[:, 136:218], 75)
    if min(left, right) < 125:
        return None
    columns = np.percentile(paper, 65, axis=0)
    fold = 106 + int(np.argmin(columns[106:134]))
    shoulder = min(np.median(columns[88:104]), np.median(columns[136:152]))
    shadow = shoulder - columns[fold]
    if shadow >= 6:
        return round(width * fold / 240)
    if aspect >= 1.28 and min(left, right) >= 165:
        return width // 2
    return None


def split_pages(image):
    seam = spread_seam(image)
    if seam is None:
        return [image]
    width, height = image.size
    overlap = max(1, round(width * 0.018))
    return [
        image.crop((0, 0, seam + overlap, height)),
        image.crop((seam - overlap, 0, width, height)),
    ]


def enhance(image):
    pixels = np.asarray(image, dtype=np.float32)
    radius = max(12, min(image.size) * 0.04)
    background = np.asarray(image.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
    normalized = np.clip(238 * pixels / np.maximum(background, 45), 0, 255)
    result = Image.fromarray(normalized.astype(np.uint8))
    result = ImageEnhance.Contrast(result).enhance(1.18)
    result = ImageEnhance.Color(result).enhance(1.22)
    return ImageEnhance.Sharpness(result).enhance(1.30)


def zoom(image, factor):
    factor = min(factor, 2400 / max(image.size))
    return image.resize(
        tuple(max(1, round(size * factor)) for size in image.size),
        Image.Resampling.LANCZOS,
    )


def strips(image):
    width, height = image.size
    return [
        zoom(
            image.crop((0, round(start * height), width, max(round(start * height) + 1, round(end * height)))),
            1.5,
        )
        for start, end in STRIP_RANGES
    ]


def dispute_crop(original, enhanced, bounds):
    """Stack the same region in original and enhanced color at up to 2.6x."""
    width, height = original.size
    left, top, right, bottom = bounds
    box = (
        max(0, int(width * (left - 0.025))),
        max(0, int(height * (top - 0.02))),
        min(width, round(width * (right + 0.025))),
        min(height, round(height * (bottom + 0.02))),
    )
    plain = zoom(original.crop(box), 2.6)
    contrast = zoom(enhanced.crop(box), 2.6)
    canvas = Image.new("RGB", (plain.width, plain.height * 2 + 12), "white")
    canvas.paste(plain, (0, 0))
    canvas.paste(contrast, (0, plain.height + 12))
    return canvas
