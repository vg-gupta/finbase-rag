import os
import streamlit as st
from rag import Index, answer

st.set_page_config(page_title="FinBase Support Assistant", page_icon="💬")
try:
    for key in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except Exception:
    pass  # no secrets file

@st.cache_resource(show_spinner="Indexing documents...")
def get_index():
    return Index()

def show(r):
    st.markdown(r["answer"].replace("$", "\\$"))
    for s in r["sources"]:
        with st.expander(f"[{s['n']}] {s['doc']} — {s['section']}, p. {s['page']}"):
            st.text(s["text"])
    st.caption(f"Mode: {r['mode']}")

index = get_index()
st.title("FinBase Support Assistant")
st.caption(f"{len(index.chunks)} chunks · retrieval: BM25 + {index.backend}")
chat = st.session_state.setdefault("chat", [])
if st.sidebar.button("Clear chat"):
    chat.clear()
for q, r in chat:
    st.chat_message("user").write(q)
    with st.chat_message("assistant"):
        show(r)
if q := st.chat_input("Ask about accounts, cards, loans, UPI, deposits or KYC"):
    st.chat_message("user").write(q)
    r = answer(index, q, [x for x, _ in chat])
    with st.chat_message("assistant"):
        show(r)
    chat.append((q, r))
