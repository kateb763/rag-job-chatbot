import streamlit as st
from rag_chain import ask_rag, get_retriever

# Cache retriever so Chroma and embeddings are only loaded once per session
@st.cache_resource
def load_rag_components():
    try:
        return get_retriever()
    except ValueError as e:
        st.error(f"{e}")
        st.stop()
    except ConnectionError as e:
        st.error(f"{e}")
        st.stop()

st.title("Simple RAG Chatbot")

retriever = load_rag_components()

# Persist conversation history across Streamlit reruns
if "history" not in st.session_state:
    st.session_state.history = []

query = st.text_input("Ask a question")

if query:
    try:
        answer, docs = ask_rag(query, retriever, st.session_state.history)
        st.session_state.history.append({"question": query, "answer": answer})

        st.write("## Answer")
        st.write(answer)

        # Show retrieved chunks with source metadata for traceability
        st.write("## Retrieved Context")
        for i, d in enumerate(docs):
            title = d.metadata.get("title", "unknown")
            company = d.metadata.get("company_name", "")
            location = d.metadata.get("location", "")
            st.write(f"**Chunk {i+1} — {title} @ {company} ({location})**")
            st.write(d.page_content)

    except ConnectionError as e:
        st.error(f"{e}")