"""Optional Streamlit demo. No relevance labels or hosted APIs."""

import streamlit as st

from search import Engine

st.set_page_config(page_title="FiQA | Passage search", layout="wide")


@st.cache_resource
def engine():
    return Engine()


st.caption("SI 650   /   FINANCIAL QUESTION ANSWERING")
st.title("Search FiQA passages")
st.write("Compare exact keyword matches with semantic matches across 57,638 passages.")
with st.form("search"):
    text = st.text_input(
        "Financial question", value="How can I improve my credit score?"
    )
    left, right = st.columns([2, 1])
    mode = left.radio("Retrieval", ["Compare both", "BM25", "E5"], horizontal=True)
    k = right.number_input("Results per method", 1, 100, 10)
    submit = st.form_submit_button("Search", type="primary")
if submit:
    if not text.strip():
        st.warning("Enter a question to search.")
        st.stop()
    try:
        with st.spinner("Preparing the index and searching passages…"):
            e = engine()
            results = e.query(
                text, "both" if mode == "Compare both" else mode.lower(), k
            )
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(str(exc))
        st.stop()
    st.caption(
        "Scores use different scales. These are retrieved historical passages, not verified financial advice."
    )
    for col, (method, ranking) in zip(st.columns(len(results)), results.items()):
        with col:
            st.subheader(
                "BM25 · Keyword search" if method == "BM25" else "E5 · Semantic search"
            )
            for i, (did, score) in enumerate(ranking, 1):
                with st.container(border=True):
                    st.caption(
                        f"RANK {i}    /    DOCUMENT {did}    /    SCORE {score:.4f}"
                    )
                    passage = e.corpus[did] or "[empty passage]"
                    st.text(passage[:340] + ("…" if len(passage) > 340 else ""))
                    if len(passage) > 340:
                        with st.expander("Read full passage"):
                            st.text(passage)
