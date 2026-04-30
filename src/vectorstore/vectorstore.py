"""vector store module for document embedding and retrieval"""

from typing import List
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

class VectorStore:
    """Manages vector store operations"""
    
    def __init__(self):
        """Initialize vector store with Openai embeddings"""
        self.embedding=OpenAIEmbeddings()
        self.vectorstore=None
        self.retriever=None
    
    def create_vectorstore(self,documents:List[Document]):
        """
        create vector store from documents
        
        Args:
            documents:list of documents to embed
        """
        self.vectorstore=FAISS.from_documents(documents,self.embedding)
        self.retriever=self.vectorstore.as_retriever()
    
    def get_retriever(self):
        """
        Get the retriever instance

        Returns:
            Retriever instance
        """
        if self.retriever is None:
            raise ValueError("vector store not initialized. Call create_vectorstore first.")
        return self.retriever
    
    def retrieve(self,query:str,k:int=4)->List[Document]:
        """
        Retrieve relevant documents for a query

        Args:
            query:search query
            k:Number of documents to retrieve
        
        Returns:
            List of documents to retrieve
        """
        if self.retriever is None:
            raise ValueError("vector store not initalized. Call create_vectorstore first")
        return self.retriever.invoke(query)