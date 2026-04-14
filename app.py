import streamlit as st
from rag_chain import ask_rag, get_retriever

@st.cache_resource
def load_rag_components():
    try:
        return get_retriever()
    except ValueError as e:
        st.error(f"{e}")  # DB empty
        st.stop()
    except ConnectionError as e:
        st.error(f"{e}")  # Chroma failed to load
        st.stop()

st.title("Simple RAG Chatbot")

retriever = load_rag_components()

if "history" not in st.session_state:
    st.session_state.history = []

query = st.text_input("Ask a question")

if query:
    try:
        answer, docs = ask_rag(query, retriever, st.session_state.history)
        st.session_state.history.append({"question": query, "answer": answer})

        st.write("## Answer")
        st.write(answer)

        st.write("## Retrieved Context")
        for i, d in enumerate(docs): 
            title = d.metadata.get("title", "unknown")
            company = d.metadata.get("company_name", "")
            location = d.metadata.get("location", "")
            st.write(f"**Chunk {i+1} — {title} @ {company} ({location})**")
            st.write(d.page_content)

    except ConnectionError as e:
        st.error(f"{e}") 