import glob, os, time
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
def get_index(signature):  # signature changes when a PDF changes, so the cache is never stale
    return Index()

def show(r):
    if r["notice"]:
        st.warning(r["notice"])
    if r["status"] == "answered":
        st.markdown(r["answer"].replace("$", "\\$"))
    else:
        st.info(r["answer"])
    for s in r["sources"]:
        with st.expander(f"[{s['id']}] {s['doc']} — {s['section']}, p. {s['page']}"):
            for quote in s["quotes"]:
                st.success(quote)
            st.text(s["text"])
    st.caption(f"Mode: {r['mode']}")
    with st.expander("Technical details"):
        st.json({"retrieval": "BM25 + " + index.backend + ", RRF", "search query": r["query"],
                 "coverage": r["coverage"], "top similarity": r["similarity"], "seconds": r["seconds"],
                 "chunks": [{"id": h["chunk_id"], "rrf": h["rrf"], "similarity": h["similarity"]} for h in r["hits"]]})

try:
    index = get_index(tuple((p, os.path.getmtime(p)) for p in sorted(glob.glob("data/*.pdf"))))
except Exception:
    st.error("The knowledge base could not be loaded. Please contact support.")
    st.stop()
st.title("FinBase Support Assistant")
st.caption("Answers come from FinBase documents, with sources.")
chat = st.session_state.setdefault("chat", [])
if st.sidebar.button("Clear chat"):
    chat.clear()
for q, r in chat:
    st.chat_message("user").write(q)
    with st.chat_message("assistant"):
        show(r)
if q := st.chat_input("Ask about accounts, cards, loans, UPI, deposits or KYC"):
    st.chat_message("user").write(q)
    start = time.time()
    r = answer(index, q[:500], chat[-1][1]["topic"] if chat else None)
    r["seconds"] = round(time.time() - start, 2)
    with st.chat_message("assistant"):
        show(r)
    chat.append((q, r))
