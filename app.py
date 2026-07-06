"""
app.py

Streamlit interface for the LLM Response Comparator.

This app mirrors the side-by-side comparison workflow used in RLHF
(Reinforcement Learning from Human Feedback) data labeling tasks:
a human reviewer sees two candidate responses to the same prompt,
an automated heuristic score is shown as a *starting point*, and the
human makes (and can override) the final preference judgment with a
written justification -- the actual deliverable in real RLHF pipelines.

Run with:
    streamlit run app.py
"""

import csv
import json
import os
from datetime import datetime, timezone

import streamlit as st

from comparator import compare, ScoreBreakdown

REVIEWS_FILE = "reviews.csv"
CSV_FIELDNAMES = [
    "timestamp",
    "prompt",
    "response_a",
    "response_b",
    "automated_winner",
    "human_winner",
    "human_justification",
]


def save_review(row: dict) -> None:
    """Append a single review row to the local CSV file.

    Creates the file with a header on first write. Using a plain CSV
    (rather than a database) keeps the project dependency-free and makes
    the stored data easy to inspect, share, or import into a spreadsheet
    for inter-annotator agreement analysis.
    """
    file_exists = os.path.isfile(REVIEWS_FILE)
    with open(REVIEWS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


st.set_page_config(page_title="LLM Response Comparator", layout="wide")

st.title("🔍 LLM Response Comparator")
st.caption(
    "A side-by-side evaluation tool inspired by RLHF data labeling workflows. "
    "An automated heuristic score is provided as a baseline -- the final "
    "preference judgment is always made (and can be overridden) by a human reviewer."
)

st.divider()

# --- Load sample data or allow custom input ---
mode = st.radio(
    "Data source",
    ["Use sample dataset", "Enter my own prompt & responses"],
    horizontal=True,
)

prompt, response_a, response_b = "", "", ""

if mode == "Use sample dataset":
    with open("sample_data.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    labels = [f"#{item['id']} — {item['prompt'][:60]}..." for item in dataset]
    selected = st.selectbox("Choose an example", labels)
    idx = labels.index(selected)
    item = dataset[idx]
    prompt, response_a, response_b = item["prompt"], item["response_a"], item["response_b"]
else:
    prompt = st.text_area("Prompt", height=80)
    col1, col2 = st.columns(2)
    with col1:
        response_a = st.text_area("Response A", height=200)
    with col2:
        response_b = st.text_area("Response B", height=200)

if prompt and response_a and response_b:
    result = compare(prompt, response_a, response_b)

    st.subheader("Prompt")
    st.info(prompt)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Response A")
        st.write(response_a)
        st.metric("Automated Score", result.score_a.total)
        with st.expander("Score breakdown"):
            st.json(result.score_a.__dict__)

    with col_b:
        st.subheader("Response B")
        st.write(response_b)
        st.metric("Automated Score", result.score_b.total)
        with st.expander("Score breakdown"):
            st.json(result.score_b.__dict__)

    st.divider()
    st.subheader("🤖 Automated Verdict (baseline suggestion)")
    st.write(f"**Suggested winner:** Response {result.winner}")
    st.write(f"**Reasoning:** {result.justification}")

    st.divider()
    st.subheader("🧑‍⚖️ Human Review (final judgment)")
    st.caption(
        "As in real RLHF annotation, the human reviewer makes the final call "
        "and can agree with or override the automated suggestion."
    )

    human_verdict = st.radio(
        "Your final verdict",
        ["Response A", "Response B", "Tie"],
        horizontal=True,
        index=["Response A", "Response B", "Tie"].index(
            f"Response {result.winner}" if result.winner in ("A", "B") else "Tie"
        ),
    )
    human_justification = st.text_area(
        "Your justification (required for a real annotation submission)",
        placeholder="Explain in your own words why you agree or disagree with the automated score...",
    )

    if st.button("Submit review"):
        if not human_justification.strip():
            st.warning("Please add a justification before submitting.")
        else:
            submission = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "prompt": prompt,
                "response_a": response_a,
                "response_b": response_b,
                "automated_winner": result.winner,
                "human_winner": human_verdict,
                "human_justification": human_justification,
            }
            save_review(submission)
            st.success(f"Review saved to {REVIEWS_FILE}.")
            st.json(submission)

    st.divider()
    with st.expander("📄 View saved reviews"):
        if os.path.isfile(REVIEWS_FILE):
            with open(REVIEWS_FILE, "r", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
            st.write(f"{len(reader)} review(s) saved so far.")
            st.dataframe(reader, use_container_width=True)
        else:
            st.write("No reviews saved yet.")
else:
    st.info("Select a sample or enter your own prompt/responses above to begin.")
