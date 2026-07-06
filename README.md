# LLM Response Comparator

A side-by-side evaluation tool for comparing two LLM-generated responses to
the same prompt — inspired by the response comparison and preference
labeling tasks used in **RLHF (Reinforcement Learning from Human Feedback)**
data annotation workflows (e.g. Outlier AI, Scale AI, Surge AI).

## Why this project

Human preference labeling is the backbone of RLHF: an annotator reviews two
candidate responses and decides which one better satisfies the prompt,
providing a written justification. This project builds a small tool that
mirrors that workflow end-to-end:

1. An **automated heuristic score** is computed for each response, based on
   completeness, structure, keyword coverage of the prompt, and readability.
2. The tool proposes a **baseline verdict** with a written rationale.
3. A **human reviewer** (the actual annotator) sees this baseline, and makes
   the final call — agreeing with it or overriding it with their own
   justification.

The automated score is intentionally a *simple, transparent heuristic* —
not a machine learning model. It is meant to demonstrate the kind of
structured, criteria-based thinking used in real annotation rubrics, while
making clear that **the human judgment is always the final and most
important layer** — which is the whole point of RLHF.

A note on scoring criteria
The automated score is a weighted combination of four heuristics: length/completeness (25%), structure (20%), keyword coverage (35%), and readability (20%). Keyword coverage carries the highest weight, since it's the closest proxy for whether a response actually addresses the prompt's intent.
This weighting is also a useful illustration of the heuristic's limits. In the REST API example included in this project, Response B (a dense, jargon-heavy definition) scores slightly higher than Response A (a clear, beginner-friendly explanation using an analogy) — largely because B repeats more of the prompt's technical vocabulary. A human reviewer would likely prefer Response A for the stated audience ("someone new to programming"), even though it scores marginally lower.
This is intentional, not a bug to hide: it demonstrates why the automated score is only a starting point, and why criteria weights should be tuned to context (e.g. keyword coverage matters less when evaluating explanations aimed at beginners). The final judgment call always belongs to the human reviewer.

## Features

- Rubric-based scoring across 4 dimensions: length/completeness, structure,
  keyword coverage, and readability
- Written, human-readable justification for the automated verdict
- Interactive Streamlit UI for side-by-side review
- Human override with mandatory written justification (mirrors real
  annotation submission requirements)
- Reviews are persisted locally to `reviews.csv`, so submitted judgments
  aren't lost between sessions and can be inspected or analyzed later
- Includes a small demo dataset of 5 original prompt/response pairs
- Also runnable as a plain CLI script (no browser needed)

## Project structure

```
response-comparator/
├── app.py             # Streamlit web interface
├── comparator.py       # Core scoring logic (also runnable standalone)
├── sample_data.json    # Example prompt/response pairs
├── requirements.txt
└── README.md
```

## How to run

### Web interface (recommended)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints in your terminal.

### Command line only

```bash
python comparator.py
```

This prints the automated score and verdict for every example in
`sample_data.json`.

## Example output (CLI)

```
Prompt: Write a Python function that returns the second largest number in a list.
  Score A: 7.11 | Score B: 5.91
  Winner: Response A
  Justification: Response A is more readable. Overall score difference: 1.2 points, favoring Response A.
```

Note: in this specific example, Response B actually handles edge cases
(duplicate values, lists with fewer than 2 unique numbers) more robustly
than Response A — something the simple heuristic doesn't fully capture.
This is a deliberate example included in the demo dataset: it shows exactly
why automated scoring is only a *starting point*, and why human review is
essential in RLHF pipelines.

## Data storage

Every submitted review is appended to a local `reviews.csv` file (created
automatically on first submission), with columns: `timestamp`, `prompt`,
`response_a`, `response_b`, `automated_winner`, `human_winner`, and
`human_justification`. This file is excluded from version control via
`.gitignore`, since it holds local session data rather than project code.
You can open it directly in Excel/Sheets, or load it with `pandas` for
inter-annotator agreement analysis if multiple reviewers use the tool.

## Possible extensions

- Add a code-correctness checker (e.g. run unit tests against code
  responses) as an additional rubric dimension
- Move storage from CSV to a lightweight database (e.g. SQLite) if the
  review volume grows large
- Add support for evaluating more than 2 responses at once (best-of-N)

## About this project

Built as part of a portfolio demonstrating practical skills for AI training
data / RLHF annotation work, combining hands-on labeling experience with
Python development.
