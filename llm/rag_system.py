"""
RAG System with Vector Databases
Integrates: FAISS, ChromaDB, LangChain, OpenAI, Hugging Face Transformers
"""

import os
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

# LangChain imports
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain.embeddings import OpenAIEmbeddings, HuggingFaceEmbeddings
    from langchain.vectorstores import FAISS, Chroma
    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate
    from langchain_openai import ChatOpenAI
    from langchain.schema import Document
    LANGCHAIN_AVAILABLE = True
except (ImportError, OSError) as e:
    LANGCHAIN_AVAILABLE = False
    print(f"Warning: LangChain not available or failed to initialize: {e}")


# FAISS import
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("Warning: FAISS not available")

# ChromaDB import
try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    print("Warning: ChromaDB not available")

# Transformers for embeddings
try:
    from sentence_transformers import SentenceTransformer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: sentence-transformers not available")

# Pinecone import
try:
    import pinecone
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False
    print("Warning: Pinecone client not available")

from pydantic import BaseModel, Field

class MetadataFilter(BaseModel):
    category: Optional[str] = None
    min_accuracy: Optional[float] = None
    timestamp_after: Optional[str] = None



class RAGSystem:
    """
    Retrieval-Augmented Generation system for intelligent ML assistance
    """
    
    def __init__(
        self,
        embedding_model: str = "openai",
        vector_store: str = "faiss",
        persist_directory: str = "./vector_db",
        pinecone_api_key: Optional[str] = None,
        pinecone_env: Optional[str] = None,
        pinecone_index: Optional[str] = None
    ):

        """
        Initialize RAG system
        
        Args:
            embedding_model: 'openai' or 'huggingface'
            vector_store: 'faiss' or 'chromadb'
            persist_directory: Directory to persist vector store
        """
        self.embedding_model_name = embedding_model
        self.vector_store_type = vector_store
        self.persist_directory = persist_directory
        
        # Initialize Pinecone if selected
        if vector_store == "pinecone" and PINECONE_AVAILABLE:
            api_key = pinecone_api_key or os.getenv("PINECONE_API_KEY")
            env = pinecone_env or os.getenv("PINECONE_ENVIRONMENT")
            if api_key and env:
                pinecone.init(api_key=api_key, environment=env)
                self.pinecone_index_name = pinecone_index or "meta-ai-index"
                # Ensure index exists (simplified for now)
                if self.pinecone_index_name not in pinecone.list_indexes():
                    pinecone.create_index(self.pinecone_index_name, dimension=1536) # Default for OpenAI
                self.pinecone_index = pinecone.Index(self.pinecone_index_name)
        
        # Initialize embeddings

        if embedding_model == "openai":
            self.embeddings = OpenAIEmbeddings()
        elif embedding_model == "huggingface":
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
        else:
            raise ValueError(f"Unknown embedding model: {embedding_model}")
        
        # Initialize vector store
        self.vector_store = None
        self.documents = []
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0.7
        )
        
        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
    
    # ==========================================
    # DOCUMENT INGESTION
    # ==========================================
    
    def ingest_documents(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ):
        """
        Ingest documents into vector store
        
        Args:
            documents: List of document texts
            metadata: Optional metadata for each document
        """
        if not LANGCHAIN_AVAILABLE:
            print("LangChain not available")
            return
        
        # Create Document objects
        if metadata is None:
            metadata = [{"source": f"doc_{i}"} for i in range(len(documents))]
        
        docs = [
            Document(page_content=doc, metadata=meta)
            for doc, meta in zip(documents, metadata)
        ]
        
        # Split documents
        split_docs = self.text_splitter.split_documents(docs)
        self.documents.extend(split_docs)
        
        # Create or update vector store
        if self.vector_store_type == "faiss":
            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(split_docs, self.embeddings)
            else:
                self.vector_store.add_documents(split_docs)
        
        elif self.vector_store_type == "pinecone" and PINECONE_AVAILABLE:
            # Pinecone ingestion via LangChain integration
            try:
                from langchain.vectorstores import Pinecone as LangChainPinecone
                self.vector_store = LangChainPinecone.from_documents(
                    split_docs, 
                    self.embeddings, 
                    index_name=self.pinecone_index_name
                )
            except Exception as e:
                print(f"Pinecone ingestion failed: {e}")

        # Persist
        if self.vector_store_type == "chromadb" and hasattr(self.vector_store, 'persist'):
            self.vector_store.persist()

    
    def ingest_experiment_results(
        self,
        experiment_data: Dict[str, Any]
    ):
        """
        Ingest ML experiment results
        
        Args:
            experiment_data: Dictionary containing experiment metadata and results
        """
        # Convert experiment to text
        doc_text = self._format_experiment_as_text(experiment_data)
        
        metadata = {
            "type": "experiment",
            "experiment_id": experiment_data.get("id", "unknown"),
            "timestamp": experiment_data.get("timestamp", ""),
            "models": str(experiment_data.get("models", [])),
            "best_model": experiment_data.get("best_model", ""),
            "best_accuracy": experiment_data.get("best_accuracy", 0.0)
        }
        
        self.ingest_documents([doc_text], [metadata])
    
    def _format_experiment_as_text(self, experiment_data: Dict) -> str:
        """Format experiment data as searchable text"""
        text = f"""
        Experiment ID: {experiment_data.get('id', 'N/A')}
        Timestamp: {experiment_data.get('timestamp', 'N/A')}
        Dataset: {experiment_data.get('dataset', 'N/A')}
        Target Column: {experiment_data.get('target_column', 'N/A')}
        
        Models Trained: {', '.join(experiment_data.get('models', []))}
        Best Model: {experiment_data.get('best_model', 'N/A')}
        
        Metrics:
        """
        
        for model, metrics in experiment_data.get('metrics', {}).items():
            text += f"\n{model}:\n"
            for metric, value in metrics.items():
                text += f"  - {metric}: {value:.4f}\n"
        
        return text
    
    # ==========================================
    # RETRIEVAL
    # ==========================================
    
    def search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Document, float]]:
        """
        Search for relevant documents with optional metadata filtering
        """
        if self.vector_store is None:
            return []
        
        # Robust filtering logic (works for FAISS, Chroma, Pinecone)
        search_kwargs = {"k": k}
        if filter_metadata:
            search_kwargs["filter"] = filter_metadata
            
        results = self.vector_store.similarity_search_with_score(
            query, 
            **search_kwargs
        )
        
        return results

    
    def find_similar_experiments(
        self,
        query: str,
        k: int = 3
    ) -> List[Dict]:
        """
        Find similar past experiments
        
        Args:
            query: Description of current problem
            k: Number of similar experiments to return
            
        Returns:
            List of experiment metadata
        """
        results = self.search(
            query,
            k=k,
            filter_metadata={"type": "experiment"}
        )
        
        experiments = []
        for doc, score in results:
            experiments.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "similarity_score": score
            })
        
        return experiments
    
    # ==========================================
    # QUESTION ANSWERING
    # ==========================================
    
    def answer_question(
        self,
        question: str,
        context_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:

        """
        Answer questions using RAG
        
        Args:
            question: User question
            context_k: Number of context documents to retrieve
            
        Returns:
            Dictionary with answer and sources
        """
        if self.vector_store is None:
            return {
                "answer": "No knowledge base available. Please ingest documents first.",
                "sources": []
            }
        
        # Create custom prompt
        prompt_template = """
        You are an expert ML engineer assistant. Use the following context to answer the question.
        If you don't know the answer, say so. Don't make up information.
        
        Context:
        {context}
        
        Question: {question}
        
        Detailed Answer:
        """
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create retrieval chain with filtering support
        retriever_kwargs = {"k": context_k}
        if filter_metadata:
            retriever_kwargs["search_kwargs"] = {"filter": filter_metadata}
            
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(**retriever_kwargs),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )

        
        # Get answer
        result = qa_chain({"query": question})
        
        # Format sources
        sources = []
        for doc in result.get("source_documents", []):
            sources.append({
                "content": doc.page_content[:200] + "...",
                "metadata": doc.metadata
            })
        
        return {
            "answer": result["result"],
            "sources": sources,
            "question": question
        }
    
    # ==========================================
    # ADVANCED QUERY ENGINE
    # ==========================================
    
    def advanced_query(
        self,
        query: str,
        k: int = 5
    ) -> Dict[str, Any]:
        """
        Advanced RAG flow: 
        1. Classify query category
        2. Filtered vector search
        3. Structured answering
        """
        # 1. Classify Query (Autonomous Categorization)
        classification_prompt = f"""
        Classify the following query into ONE of these categories: 
        ['Experiment', 'Code', 'Documentation', 'General']
        
        Query: {query}
        
        Category:"""
        
        category = self.llm.predict(classification_prompt).strip()
        print(f"Query classified as: {category}")
        
        # 2. Filtered Search
        filter_meta = {"category": category} if category != "General" else None
        
        # 3. Answer Question
        result = self.answer_question(query, context_k=k, filter_metadata=filter_meta)
        result["categorization"] = category
        
        return result

    # ==========================================
    # RECOMMENDATIONS
    # ==========================================

    
    def recommend_models(
        self,
        dataset_description: str,
        problem_type: str = "classification"
    ) -> Dict[str, Any]:
        """
        Recommend models based on dataset characteristics
        
        Args:
            dataset_description: Description of the dataset
            problem_type: 'classification' or 'regression'
            
        Returns:
            Model recommendations with reasoning
        """
        # Search for similar experiments
        similar_experiments = self.find_similar_experiments(
            dataset_description,
            k=3
        )
        
        # Create recommendation prompt
        context = "\n\n".join([
            f"Similar Experiment {i+1}:\n{exp['content']}"
            for i, exp in enumerate(similar_experiments)
        ])
        
        prompt = f"""
        Based on these similar past experiments:
        
        {context}
        
        Current Problem:
        - Dataset: {dataset_description}
        - Problem Type: {problem_type}
        
        Recommend the top 3 models to try and explain why.
        Format as:
        1. Model Name - Reasoning
        2. Model Name - Reasoning
        3. Model Name - Reasoning
        """
        
        # Get LLM recommendation
        response = self.llm.predict(prompt)
        
        return {
            "recommendations": response,
            "similar_experiments": similar_experiments,
            "dataset_description": dataset_description
        }
    
    # ==========================================
    # PERSISTENCE
    # ==========================================
    
    def save(self, path: Optional[str] = None):
        """Save vector store to disk"""
        if path is None:
            path = self.persist_directory
        
        if self.vector_store_type == "faiss" and self.vector_store:
            self.vector_store.save_local(path)
        elif self.vector_store_type == "chromadb" and self.vector_store:
            if hasattr(self.vector_store, 'persist'):
                self.vector_store.persist()
    
    def load(self, path: Optional[str] = None):
        """Load vector store from disk"""
        if path is None:
            path = self.persist_directory
        
        if self.vector_store_type == "faiss":
            self.vector_store = FAISS.load_local(path, self.embeddings)
        elif self.vector_store_type == "chromadb":
            self.vector_store = Chroma(
                persist_directory=path,
                embedding_function=self.embeddings
            )


class HybridSearch:
    """
    Hybrid search combining semantic (vector) and keyword search
    """
    
    def __init__(self, rag_system: RAGSystem):
        """
        Initialize hybrid search
        
        Args:
            rag_system: RAG system instance
        """
        self.rag_system = rag_system
        self.keyword_index = {}
    
    def index_keywords(self, documents: List[Document]):
        """Build keyword index"""
        for i, doc in enumerate(documents):
            words = doc.page_content.lower().split()
            for word in words:
                if word not in self.keyword_index:
                    self.keyword_index[word] = []
                self.keyword_index[word].append(i)
    
    def keyword_search(self, query: str, k: int = 5) -> List[int]:
        """Keyword-based search"""
        query_words = query.lower().split()
        scores = {}
        
        for word in query_words:
            if word in self.keyword_index:
                for doc_idx in self.keyword_index[word]:
                    scores[doc_idx] = scores.get(doc_idx, 0) + 1
        
        # Sort by score
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_idx for doc_idx, _ in sorted_docs[:k]]
    
    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        semantic_weight: float = 0.7
    ) -> List[Document]:
        """
        Combine semantic and keyword search
        
        Args:
            query: Search query
            k: Number of results
            semantic_weight: Weight for semantic search (0-1)
            
        Returns:
            List of documents
        """
        # Semantic search
        semantic_results = self.rag_system.search(query, k=k)
        
        # Keyword search
        keyword_indices = self.keyword_search(query, k=k)
        
        # Combine results (simple approach)
        combined = {}
        
        for doc, score in semantic_results:
            doc_id = id(doc)
            combined[doc_id] = {
                'doc': doc,
                'score': score * semantic_weight
            }
        
        for idx in keyword_indices:
            if idx < len(self.rag_system.documents):
                doc = self.rag_system.documents[idx]
                doc_id = id(doc)
                if doc_id in combined:
                    combined[doc_id]['score'] += (1 - semantic_weight)
                else:
                    combined[doc_id] = {
                        'doc': doc,
                        'score': (1 - semantic_weight)
                    }
        
        # Sort by combined score
        sorted_results = sorted(
            combined.values(),
            key=lambda x: x['score'],
            reverse=True
        )
        
        return [item['doc'] for item in sorted_results[:k]]


# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def create_rag_from_experiments(
    experiments: List[Dict],
    embedding_model: str = "openai",
    vector_store: str = "faiss"
) -> RAGSystem:
    """
    Create RAG system from experiment history
    
    Args:
        experiments: List of experiment dictionaries
        embedding_model: Embedding model to use
        vector_store: Vector store type
        
    Returns:
        Initialized RAG system
    """
    rag = RAGSystem(
        embedding_model=embedding_model,
        vector_store=vector_store
    )
    
    for exp in experiments:
        rag.ingest_experiment_results(exp)
    
    return rag
