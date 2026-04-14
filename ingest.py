from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

def load_documents():
    loader = CSVLoader(
        file_path="Downloads/gsearch_jobs.csv",
        content_columns=["description"],
        metadata_columns=["title", "company_name", "location", "salary"]
    )
    docs = loader.load()
    return docs[:50]  # cap at 50 for cpu


def main():
    docs = load_documents()
    print(f"Loaded {len(docs)} job postings")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "]
    )

    chunks = splitter.split_documents(docs)
    chunks = list({chunk.page_content: chunk for chunk in chunks}.values())
    print(f"Created {len(chunks)} chunks after deduplication")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    print("Ingestion complete.")


if __name__ == "__main__":
    main()