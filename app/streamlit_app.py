"""Streamlit demo of E2: check a Vietnamese claim against a news article (ADR-0005).

Run: python -m streamlit run app/streamlit_app.py
The model files are downloaded once from the GitHub pre-release and verified by checksum; set
VI_FAKEGUARD_MODEL_DIR to use a local copy instead.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from vi_fakeguard.explain import DEMO
from vi_fakeguard.predict import DEFAULT_TAG, LABEL_NAMES, Explanation, Verdict, download_model

CACHE = Path.home() / ".cache" / "vi-fakeguard" / DEFAULT_TAG
EXAMPLE_ARTICLE = (
    "Sáng nay, Sở Giao thông thành phố thông báo tuyến xe buýt số 12 sẽ tạm dừng hoạt động trong "
    "ba ngày để sửa chữa mặt đường. Trong thời gian này, hành khách có thể dùng tuyến số 15 chạy "
    "song song. Tuyến số 12 dự kiến chạy lại từ thứ Hai tuần sau."
)
EXAMPLE_CLAIM = "Tuyến xe buýt số 12 dừng hoạt động một tuần."


class _StubVerifier:
    """Used only by the UI test (VI_FAKEGUARD_DEMO_STUB=1); never in the real demo."""

    def explain(self, claim: str, article: str) -> Explanation:
        if not claim.strip() or not article.strip():
            raise ValueError("both a claim and an article are needed")
        probs = {"Supported": 0.03, "Refuted": 0.95, "Not Enough Information": 0.02}
        if "low confidence" in claim:
            probs = {"Supported": 0.3, "Refuted": 0.45, "Not Enough Information": 0.25}
        sentences = ["Câu thứ nhất.", "Câu thứ hai."]
        return Explanation(
            Verdict("Refuted", probs, " ".join(sentences)),
            sentences,
            [0.05, 0.6],
            1,
            {"numbers": ["7"], "names": ["Đà Nẵng"]},
        )


@st.cache_resource(show_spinner="Loading the model (first run downloads about 1.1 GB)...")
def load_verifier():
    if os.environ.get("VI_FAKEGUARD_DEMO_STUB") == "1":
        return _StubVerifier()
    from vi_fakeguard.predict import Verifier

    local = os.environ.get("VI_FAKEGUARD_MODEL_DIR")
    model_dir = Path(local) if local else download_model(CACHE)
    return Verifier.from_dir(model_dir)


st.set_page_config(page_title="vi-fakeguard", page_icon=None, layout="centered")
st.title("Vietnamese claim verification")
st.caption(
    "Checks a claim against the article you paste: Supported, Refuted or Not Enough Information. "
    "It does not know whether the article itself is true."
)

claim = st.text_input("Claim", value=EXAMPLE_CLAIM)
article = st.text_area("Article", value=EXAMPLE_ARTICLE, height=220)

WORDING = {
    "relied_on_most": "The verdict relied on this sentence most",
    "changes_verdict_most": "Removing this sentence changes the verdict most",
}
HINT_LABELS = {"numbers": "Number", "names": "Name"}


def show(result: Explanation) -> None:
    verdict = result.verdict
    st.subheader(verdict.label)
    st.bar_chart({name: [verdict.probabilities[name]] for name in LABEL_NAMES}, horizontal=True)
    threshold = DEMO["warning_threshold"]
    if threshold is not None and max(verdict.probabilities.values()) < threshold:
        st.warning(
            f"Low confidence (below {threshold:.2f}). On held-out claims, verdicts this unsure "
            "were right less than half of the time."
        )
    st.markdown("**Sentences the model read**")
    if not result.sentences:
        st.info("(no sentence found)")
    for i, sentence in enumerate(result.sentences):
        if i == result.key:
            st.info(
                f"{sentence}\n\n{WORDING[DEMO['occlusion_wording']]}: removing it lowers the "
                f"probability of {verdict.label} by {result.drops[i]:.2f}."
            )
        else:
            note = f" (removing it: {result.drops[i]:+.2f})" if result.drops else ""
            st.caption(sentence + note)
    hints = [
        f"{HINT_LABELS[kind]} in the claim not found in these sentences: {', '.join(items)}"
        for kind, items in result.missing.items()
        if items and DEMO["show_hints"].get(kind)
    ]
    if hints:
        st.markdown("**Hints** (simple rules, not the model's reasoning)")
        for hint in hints:
            st.markdown(f"- {hint}")


if st.button("Check", type="primary"):
    try:
        result = load_verifier().explain(claim, article)
    except ValueError as error:
        st.error(str(error))
    else:
        show(result)

st.divider()
st.caption(
    "Model E2: XLM-R base fine-tuned on ViFactCheck with two retrieved sentences. Test macro-F1, "
    "how the explanations were checked, and limits: see docs/MODEL_CARD.md in the repository."
)
