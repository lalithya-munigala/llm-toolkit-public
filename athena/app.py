import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from answer import answer_question
from retrieve import get_model, get_collection

st.set_page_config(page_title="Athena — Study Notes RAG", page_icon="🧠")


@st.cache_resource
def load_resources():
    """Load the embedding model and Chroma collection once, cached across reruns."""
    return get_model(), get_collection()


load_resources()

st.title("🧠 Athena")
st.caption("Ask a question. Athena answers from your notes first, with citations.")

allow_web = st.sidebar.checkbox("Search the web when my notes don't cover it", value=True)

query = st.text_input("Your question:")

if query:
    with st.spinner("Thinking..."):
        result = answer_question(query, allow_web=allow_web)

    st.markdown("### Answer")
    if result["source"] == "web":
        st.info("Your notes didn't cover this, so Athena searched the web. Sources are named in the answer.")
        st.write(result["answer"])
    elif result["refused"]:
        st.warning(result["answer"])
    else:
        st.write(result["answer"])

    with st.sidebar:
        if result["trace"]:
            with st.expander(f"Tool calls ({result['steps']} steps)"):
                for t in result["trace"]:
                    st.markdown(f"**Step {t['step']}: {t['tool']}**")
                    st.code(str(t["args"]))

        st.markdown("### Closest chunks in your notes")
        for c in result["chunks"][:3]:
            st.markdown(f"**{c['source']}**, page {c['page']}")
            st.caption(f"distance: {c['distance']:.4f}")
            st.text(c["text"][:200] + "...")
            st.divider()