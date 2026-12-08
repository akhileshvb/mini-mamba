"""A held-out, mixed-domain prompt suite for decoding-speed studies (not WikiText, never tuned on).

Base-model prompts: the start of a document of each kind, so the continuation is in that domain.
Speculative decoding speed depends on how predictable the continuation is (code, lists and quoted text
are easy; open prose is hard), so a speedup is reported per category and overall, never on one domain.
"""

PROMPTS: dict[str, list[str]] = {
    "code": [
        "def merge_sort(arr):\n    \"\"\"Sort a list with merge sort.\"\"\"\n",
        "import numpy as np\n\n\nclass LinearRegression:\n    def __init__(self, lr=0.01, epochs=100):\n",
        "// Express server with two routes\nconst express = require('express');\nconst app = express();\n\n",
        "SELECT customers.name, COUNT(orders.id) AS n_orders\nFROM customers\n",
        "#include <stdio.h>\n\n/* Print the first n prime numbers. */\nint main(void) {\n",
    ],
    "chat": [
        "Question: What causes the seasons on Earth?\nAnswer:",
        "User: Can you explain what a hash table is and when I should use one?\nAssistant:",
        "Q: How do vaccines train the immune system?\nA:",
        "Customer: My laptop battery drains very quickly even when idle. What can I check?\nSupport agent:",
    ],
    "math": [
        "Problem: A train travels 300 km in 2.5 hours. What is its average speed in km/h?\nSolution:",
        "Theorem. There are infinitely many prime numbers.\nProof.",
        "Let f(x) = x^3 - 6x^2 + 11x - 6. To find the roots of f, we",
    ],
    "structured": [
        "Shopping list:\n1. Eggs\n2. Milk\n3.",
        '{\n  "name": "Ada Lovelace",\n  "born": 1815,\n  "occupation": "mathematician",\n',
        "| Country | Capital | Population (millions) |\n|---|---|---|\n| France | Paris | 68 |\n",
        "Monday: gym at 7am, team standup at 10am\nTuesday:",
    ],
    "prose": [
        "Once upon a time, in a village at the edge of a great forest, there lived",
        "The industrial revolution transformed the way people lived and worked.",
        "It was a cold morning in November when the detective arrived at the house on",
        "Photosynthesis is the process by which plants",
        "In his letter to the board, the CEO wrote that the company would",
    ],
    "other_language": [
        "La Révolution française a commencé en 1789 lorsque",
        "El cambio climático es uno de los mayores desafíos",
        "Die Geschichte der Stadt Berlin beginnt im",
    ],
    "rewrite": [   # continuation that should reuse the given text (summaries, edits, quotes)
        "Original: The meeting has been moved from Tuesday at 3pm to Thursday at 11am in room 204.\n"
        "Rewritten more formally: The meeting",
        "Text: Mitochondria are organelles that produce most of the chemical energy needed to power the "
        "cell's biochemical reactions.\nSummary in one sentence: Mitochondria",
    ],
}


def all_prompts() -> list[tuple[str, str]]:
    return [(cat, p) for cat, ps in PROMPTS.items() for p in ps]
