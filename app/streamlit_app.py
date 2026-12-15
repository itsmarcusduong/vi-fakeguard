"""Streamlit demo of E2: check a Vietnamese claim against a news article (ADR-0005).

Run: streamlit run app/streamlit_app.py
The model files are downloaded once from the GitHub pre-release and verified by checksum; set
VI_FAKEGUARD_MODEL_DIR to use a local copy instead.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from vi_fakeguard.predict import DEFAULT_TAG, LABEL_NAMES, Verdict, download_model

CACHE = Path.home() / ".cache" / "vi-fakeguard" / DEFAULT_TAG
EXAMPLE_ARTICLE = (
    "Sáng nay, Sở Giao thông thành phố thông báo tuyến xe buýt số 12 sẽ tạm dừng hoạt động trong "
    "ba ngày để sửa chữa mặt đường. Trong thời gian này, hành khách có thể dùng tuyến số 15 chạy "
    "song song. Tuyến số 12 dự kiến chạy lại từ thứ Hai tuần sau."
)
EXAMPLE_CLAIM = "Tuyến xe buýt số 12 dừng hoạt động một tuần."


class _StubVerifier:
    """Used only by the UI test (VI_FAKEGUARD_DEMO_STUB=1); never in the real demo."""

    def verify(self, claim: str, article: str) -> Verdict:
        if not claim.strip() or not article.strip():
            raise ValueError("both a claim and an article are needed")
        return Verdict(
            "Refuted", {"Supported": 0.1, "Refuted": 0.8, "Not Enough Information": 0.1}, article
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

if st.button("Check", type="primary"):
    try:
        verdict = load_verifier().verify(claim, article)
    except ValueError as error:
        st.error(str(error))
    else:
        st.subheader(verdict.label)
        st.bar_chart({name: [verdict.probabilities[name]] for name in LABEL_NAMES}, horizontal=True)
        st.markdown("**Sentences the model read**")
        st.info(verdict.evidence or "(no sentence found)")

st.divider()
st.caption(
    "Model E2: XLM-R base fine-tuned on ViFactCheck with two retrieved sentences. Test macro-F1 "
    "and limits: see docs/MODEL_CARD.md in the repository."
)
