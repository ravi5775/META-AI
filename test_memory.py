from memory.memory_manager import MemoryManager

# Test MemoryManager
try:
    mm = MemoryManager()
    print("MemoryManager initialized successfully.")

    # Ingest documents
    mm.ingest_documents()
    print("Documents ingested successfully.")

    # Query
    response = mm.query("What are some ML best practices?")
    print(f"Query response: {response}")

except Exception as e:
    print(f"Error: {e}")
