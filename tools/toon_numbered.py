"""
    License information: data/licenses/makehuman_license.txt

    Photographs for the owner: each one a JPEG 900 pixels high with its number on a yellow badge at the top left, so that one can speak of it.

      python tools/toon_numbered.py <folder> <number>=<photo.png>[,<name of the file>] [...]
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HIGH, YELLOW, DARK = 900, (255, 206, 40), (24, 26, 32)
FONTS = ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arialbd.ttf")


def font(size):
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def badged(picture, number):
    """The photograph at its height for the owner, with the badge."""
    picture = picture.convert("RGB")
    picture = picture.resize((round(picture.width * HIGH / picture.height), HIGH), Image.LANCZOS)
    draw, letters = ImageDraw.Draw(picture), font(34)
    left, top, right, bottom = draw.textbbox((0, 0), str(number), font=letters)
    draw.rounded_rectangle((14, 14, 14 + right - left + 28, 14 + bottom - top + 22), 10, fill=YELLOW)
    draw.text((28 - left, 25 - top), str(number), font=letters, fill=DARK)
    return picture


def main(words):
    folder = Path(words[0])
    folder.mkdir(parents=True, exist_ok=True)
    for word in words[1:]:
        number, _, rest = word.partition("=")
        path, _, name = rest.partition(",")
        out = folder / (name or f"{number}-{Path(path).stem}.jpg")
        badged(Image.open(path), number).save(out, quality=88)
        print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
