
import os

from chains.advanced_rag_chain import AdvancedRAGChain
from ingestion.ingestion import DocumentIngestion


class RAGService:
    def __init__(self):
        self.rag = None

    def initialize(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pdf_path = os.path.join(base_dir, "data", "OSIModel.pdf")

        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        ingestion = DocumentIngestion(pdf_path)
        chunks = ingestion.run()

        self.rag = AdvancedRAGChain(documents=chunks)

    def ask(self, question):
        if self.rag is None:
            raise RuntimeError("RAG service is not initialized")

        return self.rag.ask(question)

    def stream(self, question):
        if self.rag is None:
            raise RuntimeError("RAG service is not initialized")

        return self.rag.stream(question)


rag_service = RAGService()
