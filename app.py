import streamlit as st

from rag import answer

st.set_page_config(page_title="SteppeGuide", page_icon="🏔️")
st.title("🏔️ SteppeGuide: Kazakhstan Travel Assistant")
st.caption("Answers come only from my travel dataset (RAG with Qdrant + Ollama).")

regions = ["Any", "Almaty Region", "Astana", "Mangystau Region", "Turkistan Region"]
region = st.sidebar.selectbox("Region filter", regions)
top_k = st.sidebar.slider("Number of sources", 1, 8, 4)
threshold = st.sidebar.slider("Minimum match score", 0.30, 0.80, 0.55, 0.01)

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    st.chat_message("user").write(item["question"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        if item["sources"]:
            with st.expander("📚 Sources"):
                for s in item["sources"]:
                    st.markdown(
                        f"**[{s['n']}] {s['title']}** ({s['region']}, score {s['score']:.2f})"
                    )
                    st.caption(s["text"].replace("## ", "")[:300] + "...")

question = st.chat_input("Ask about travelling in Kazakhstan...")
if question:
    with st.spinner("Searching my travel notes..."):
        result = answer(
            question,
            region=None if region == "Any" else region,
            top_k=top_k,
            threshold=threshold,
        )
    st.session_state.history.append(
        {"question": question, "answer": result["answer"], "sources": result["sources"]}
    )
    st.rerun()