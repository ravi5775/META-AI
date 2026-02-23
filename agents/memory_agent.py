from memory.memory_manager import MemoryManager

class MemoryAgent:
    def __init__(self):
        self.memory = MemoryManager()
        # Defer document ingestion to avoid initialization errors
        # self.memory.ingest_documents()

    def consult(self, question):
        return self.memory.query(question)
