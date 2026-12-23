#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow==12.0.0"]
# ///
"""Draw the images of the `vision` case set into lab/cases/images/.

Runs use the committed PNGs, never this script: rendering depends on the local
DejaVu and Noto Sans CJK fonts. An image that changes needs a new case id and file name, and
tests/test_vision.py pins the hashes, so archived runs stay comparable.

    uv run --script scripts/make-vision-images.py [OUTPUT_DIR]
"""

from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path("/usr/share/fonts/truetype/dejavu")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "lab/cases/images"


def font(size, name="DejaVuSans"):
    return ImageFont.truetype(str(FONTS / f"{name}.ttf"), size)


def save(image, name):
    image.save(OUT / f"{name}.png", optimize=True)


def code():
    image = Image.new("RGB", (400, 160), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, 389, 149), outline="#444444", width=2)
    draw.text((200, 80), "R7K-4QX", font=font(56, "DejaVuSansMono"), fill="#111111", anchor="mm")
    save(image, "vision-code")


def shapes():
    image = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(image)
    red, blue, green = "#d62728", "#1f4fd6", "#2ca02c"
    # Row by row on a 6x3 grid; None leaves a gap.
    grid = [
        [("circle", red), ("square", blue), ("circle", blue), ("square", red), ("circle", red), ("triangle", green)],
        [("square", red), ("circle", red), ("triangle", green), None, ("square", blue), ("square", red)],
        [("circle", red), ("circle", blue), ("square", blue), ("triangle", green), ("square", red), ("circle", red)],
    ]
    for row, items in enumerate(grid):
        for column, item in enumerate(items):
            if item is None:
                continue
            shape, color = item
            x, y, r = 70 + column * 100, 90 + row * 150, 32
            if shape == "circle":
                draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
            elif shape == "square":
                draw.rectangle((x - r, y - r, x + r, y + r), fill=color)
            else:
                draw.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=color)
    save(image, "vision-shapes")


def chart():
    image = Image.new("RGB", (800, 500), "white")
    draw = ImageDraw.Draw(image)
    left, right, top, bottom = 80, 770, 70, 430
    y = lambda value: bottom - value * (bottom - top) / 50  # noqa: E731
    draw.text((400, 32), "Builds per day", font=font(24), fill="#222222", anchor="mm")
    for value in range(0, 51, 5):
        draw.line((left, y(value), right, y(value)), fill="#bbbbbb", width=1)
        draw.text((left - 12, y(value)), str(value), font=font(16), fill="#222222", anchor="rm")
    for index, (day, value) in enumerate([("Mon", 20), ("Tue", 45), ("Wed", 15), ("Thu", 35), ("Fri", 25)]):
        x = 150 + index * 135
        draw.rectangle((x - 35, y(value), x + 35, bottom), fill="#4c78a8")
        draw.text((x, bottom + 25), day, font=font(18), fill="#222222", anchor="mm")
    save(image, "vision-chart")


def screenshot():
    image = Image.new("RGB", (1280, 800), "#1e1e1e")
    draw = ImageDraw.Draw(image)
    ui, mono = font(15), font(16, "DejaVuSansMono")
    draw.rectangle((0, 0, 1279, 36), fill="#323233")
    draw.text((640, 18), "storefront - Code Editor", font=ui, fill="#cccccc", anchor="mm")
    draw.rectangle((0, 37, 239, 799), fill="#252526")
    for index, name in enumerate(["EXPLORER", "  src", "    cart", "      discount.ts", "      total.ts",
                                  "    checkout", "      address.ts", "      payment.ts", "  package.json"]):
        draw.text((14, 60 + index * 26), name, font=ui, fill="#cccccc", anchor="lm")
    draw.rectangle((240, 37, 1279, 70), fill="#2d2d2d")
    draw.rectangle((240, 37, 400, 70), fill="#1e1e1e")
    draw.text((258, 54), "discount.ts", font=ui, fill="#ffffff", anchor="lm")
    draw.text((418, 54), "payment.ts", font=ui, fill="#999999", anchor="lm")
    source = [
        "import { Cart } from './total';", "",
        "export function discount(cart: Cart, code?: string): number {",
        "  if (!code) return 0;",
        "  const rate = RATES[code] ?? 0;",
        "  return Math.round(cart.subtotal * rate);",
        "}", "",
        "const RATES: Record<string, number> = {",
        "  WINTER: 0.1,",
        "  STAFF: 0.25,",
        "};",
    ]
    for index, text in enumerate(source):
        y = 94 + index * 27
        draw.text((285, y), str(index + 12), font=mono, fill="#858585", anchor="rm")
        draw.text((305, y), text, font=mono, fill="#d4d4d4", anchor="lm")
    draw.line((240, 450, 1279, 450), fill="#555555")
    draw.text((258, 472), "TERMINAL", font=ui, fill="#ffffff", anchor="lm")
    terminal = [
        ("$ npm run check", "#d4d4d4"), ("", ""),
        ("src/cart/discount.ts:16:9 - warning: 'rate' could be inlined.", "#d7ba7d"), ("", ""),
        ("src/checkout/address.ts:47:18 - error TS2345: Argument of type 'string | undefined'", "#f48771"),
        ("  is not assignable to parameter of type 'string'.", "#f48771"), ("", ""),
        ("Found 1 error and 1 warning.", "#d4d4d4"), ("$ ", "#d4d4d4"),
    ]
    for index, (text, color) in enumerate(terminal):
        if text:
            draw.text((258, 508 + index * 27), text, font=mono, fill=color, anchor="lm")
    draw.rectangle((0, 774, 1279, 799), fill="#007acc")
    draw.text((14, 787), "main    1 error, 1 warning", font=font(13), fill="#ffffff", anchor="lm")
    draw.text((1266, 787), "Ln 16, Col 9    TypeScript", font=font(13), fill="#ffffff", anchor="rm")
    save(image, "vision-screenshot")


def gradient(top, bottom, size=(1280, 720)):
    strip = Image.new("RGB", (1, size[1]))
    for y in range(size[1]):
        t = y / (size[1] - 1)
        strip.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(top, bottom)))
    return strip.resize(size)


def glow(image, center, radius, color, strength):
    """Light falling off around a lamp."""
    mask = Image.new("L", image.size)
    x, y = center
    ImageDraw.Draw(mask).ellipse((x - radius, y - radius, x + radius, y + radius), fill=strength)
    image.paste(color, mask=mask.filter(ImageFilter.GaussianBlur(radius / 2)))


def person(draw, x, y, scale, skin, hair, coat):
    """Head and shoulders, with (x, y) at the centre of the face."""
    s = lambda *v: tuple((x if i % 2 == 0 else y) + n * scale for i, n in enumerate(v))  # noqa: E731
    draw.rounded_rectangle(s(-105, 85, 105, 520), radius=55 * scale, fill=coat)
    draw.rectangle(s(-22, 50, 22, 105), fill=skin)
    draw.ellipse(s(-62, -88, 62, 50), fill=hair)
    draw.ellipse(s(-50, -62, 50, 72), fill=skin)
    for side in (-20, 20):
        draw.ellipse(s(side - 5, -6, side + 5, 4), fill="#1a1a1a")
        draw.line(s(side - 11, -18, side + 11, -18), fill=hair, width=round(4 * scale))
    draw.line(s(-14, 40, 14, 40), fill="#7a3b34", width=round(4 * scale))


def tv_frame(image, lines, face, name):
    """Soften the scene like video, then add the channel logo and outlined subtitles."""
    image = image.filter(ImageFilter.GaussianBlur(1.5))
    draw = ImageDraw.Draw(image)
    draw.text((1225, 48), "CH 5", font=font(26, "DejaVuSans-Bold"), fill="#c8c8c8", anchor="rm")
    for index, line in enumerate(reversed(lines)):
        draw.text((640, 660 - index * 50), line, font=face, fill="white", anchor="mm",
                  stroke_width=3, stroke_fill="black")
    save(image, name)


def subtitle_english():
    image = gradient((18, 26, 48), (60, 66, 82))
    draw = ImageDraw.Draw(image)
    # A station at night: a train with lit windows, a platform, and two people.
    draw.rectangle((0, 190, 1280, 470), fill="#39424f")
    for x in range(30, 1280, 180):
        draw.rounded_rectangle((x, 230, x + 130, 340), radius=12, fill="#e8c877")
    draw.rectangle((0, 470, 1280, 720), fill="#55585c")
    draw.rectangle((0, 470, 1280, 484), fill="#d9b430")
    for x in (260, 1020):
        glow(image, (x, 90), 90, "#ffe9b0", 200)
    draw = ImageDraw.Draw(image)
    person(draw, 420, 300, 1.15, "#c98f6b", "#2a1c14", "#27354a")
    person(draw, 850, 320, 1.1, "#e0b08c", "#6b4a2b", "#7a2f35")
    tv_frame(image, ["The last train left eleven minutes ago,", "so who is waiting on platform nine?"],
             font(36), "vision-subtitle-en")


def subtitle_chinese():
    image = gradient((74, 58, 46), (44, 33, 27))
    draw = ImageDraw.Draw(image)
    # A living room in the evening: a window, a picture, a lamp, and one person.
    draw.rectangle((110, 90, 430, 390), fill="#d8cfc0")
    draw.rectangle((124, 104, 416, 376), fill="#22304d")
    draw.line((270, 104, 270, 376), fill="#d8cfc0", width=10)
    draw.rectangle((880, 120, 1040, 240), fill="#8a6a3c")
    draw.rectangle((892, 132, 1028, 228), fill="#5f8a7a")
    glow(image, (1130, 360), 130, "#ffd890", 190)
    draw = ImageDraw.Draw(image)
    draw.polygon([(1085, 310), (1175, 310), (1205, 390), (1055, 390)], fill="#f7e2b0")
    draw.rectangle((1124, 390, 1136, 560), fill="#3a2a1e")
    draw.rectangle((0, 560, 1280, 720), fill="#6b7d86")  # sofa back, a mid-tone behind the subtitle
    person(draw, 640, 290, 1.25, "#e3b793", "#15110f", "#3f5e54")
    # Face 3 of the collection is Traditional Chinese (TC).
    face = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 42, index=3)
    tv_frame(image, ["鑰匙不在抽屜裡而是在鋼琴下面"], face, "vision-subtitle-zh")


OUT.mkdir(parents=True, exist_ok=True)
for draw_image in (code, shapes, chart, screenshot, subtitle_english, subtitle_chinese):
    draw_image()
