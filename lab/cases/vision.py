"""Image cases answered as a bare JSON value: does image input work at all?

The images are committed PNGs drawn by scripts/make-vision-images.py. Never change
one in place: add a case with a new id, so archived runs stay comparable.
"""

from pathlib import Path

from . import Case, case_set
from .chat import JSON_SUFFIX

IMAGES = Path(__file__).parent / "images"

QUESTIONS = [
    ("vision-code", "What code is shown in the image? Return it as a JSON string.", "R7K-4QX"),
    ("vision-shapes", "Count the red circles and the blue squares in the image. Return a JSON object with the "
     "integer keys red_circles and blue_squares.", {"red_circles": 5, "blue_squares": 3}),
    ("vision-chart", "What value does the bar chart show for Thu? Return it as a JSON integer.", 35),
    ("vision-screenshot", "The terminal in this screenshot reports one error. Return its location as a JSON object "
     "with the keys file (the path as shown, a string) and line (an integer).",
     {"file": "src/checkout/address.ts", "line": 47}),
    ("vision-subtitle-en", "Read the subtitle in this TV frame. Return its text exactly as shown, including punctuation, "
     "as one JSON string. Join its two lines with a single space.",
     "The last train left eleven minutes ago, so who is waiting on platform nine?"),
    # Traditional Chinese: an answer converted to Simplified is wrong.
    ("vision-subtitle-zh", "Read the subtitle in this TV frame. Return its text exactly as shown, in the original "
     "language and script, as a JSON string. Do not translate it.", "鑰匙不在抽屜裡而是在鋼琴下面"),
]


@case_set("vision", "Six images: a code, shapes to count, a bar chart, an editor screenshot, and English and Chinese subtitles.")
def vision(context, output, repeat, params):
    return [
        Case(id=name, kind="vision", prompt=question + JSON_SUFFIX, expected=expected,
             images=((IMAGES / f"{name}.png").read_bytes(),))
        for name, question, expected in QUESTIONS
    ]
