from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_community.llms import Ollama


def get_retriever():
    try:
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

        if db._collection.count() == 0:
            raise ValueError("Chroma DB is empty. Run ingest.py first.")

        # Return top 5 most semantically similar chunks per query
        return db.as_retriever(search_kwargs={"k": 5})
    except ValueError as e:
        raise e
    except Exception as e:
        raise ConnectionError(f"Failed to load vector store: {e}")


def ask_rag(query, retriever, history=[]):
    try:
        docs = retriever.invoke(query)
    except Exception as e:
        raise ConnectionError(f"Retrieval failed: {e}")

    try:
        llm = Ollama(model="llama3.2")

        context = "\n\n".join([d.page_content for d in docs])

        # Format prior turns so the model can handle follow-up questions
        history_text = "\n".join(
            [f"Q: {h['question']}\nA: {h['answer']}" for h in history]
        )

        prompt = f"""You are a job description analyst. Answer questions about job postings accurately.

Rules:
- Only use information from the context below
- When referencing requirements, be specific (e.g. "Job X requires Y")
- If comparing multiple jobs, structure your answer clearly
- If not found, say "Not mentioned in any of the job postings"

Previous conversation:
{history_text}

Job Postings Context:
{context}

Question: {query}

Answer:"""

        return llm.invoke(prompt), docs
    except Exception as e:
        raise ConnectionError(f"Ollama call failed — is Ollama running? Error: {e}")