from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.tools import tool
from .load_tools_config import LoadToolsConfig

TOOLS_CFG = LoadToolsConfig()


class BIACX55ManualRAGTool:
    """
    RAG tool for BIAC X55 user manual.
    """

    def __init__(self, embedding_model: str, vectordb_dir: str, k: int, collection_name: str) -> None:
        self.embedding_model = embedding_model
        self.vectordb_dir = vectordb_dir
        self.k = k

        # Select embedding model
        if self.embedding_model.startswith("text-embedding"):
            embedder = OpenAIEmbeddings(model=self.embedding_model)
            print("[INFO] Loaded OpenAI embedding model")
        else:
            embedder = HuggingFaceEmbeddings(model_name=self.embedding_model)
            print("[INFO] Loaded HuggingFace embedding model")

        # Load Chroma DB
        self.vectordb = Chroma(
            collection_name=collection_name,
            persist_directory=self.vectordb_dir,
            embedding_function=embedder
        )

        print("Number of vectors in vectordb:", self.vectordb._collection.count(), "\n\n")


@tool
def lookup_biacx55_manual(query: str) -> str:
    """Search the BIAC X55 manual and return relevant sections."""

    rag_tool = BIACX55ManualRAGTool(
        embedding_model=TOOLS_CFG.biacx55_manual_rag_embedding_model,
        vectordb_dir=TOOLS_CFG.biacx55_manual_rag_vectordb,
        k=TOOLS_CFG.biacx55_manual_rag_k,
        collection_name=TOOLS_CFG.biacx55_manual_rag_collection_name
    )

    docs = rag_tool.vectordb.similarity_search(query, k=rag_tool.k)

    return "\n\n".join([doc.page_content for doc in docs])