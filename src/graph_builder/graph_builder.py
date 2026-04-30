"""graph builder for langgraph workflow"""

from langgraph.graph import StateGraph,END
from src.state.rag_state import RAGState
from src.nodes.reactnode import RAGNodes

class GraphBuilder:
    """builds and manages the langgraph workflow"""
    
    def __init__(self,retriever,llm):
        """
        initialze graph builder

        Args:
            retreiver:document retriever instance
            llm:language model instance
        """
        self.nodes = RAGNodes(retriever, llm)
        self.graph=None
    
    def build(self):
        """
        Build the rag workflow graph

        Returns:
            compiled graph instance
        """
        #create state graph
        builder=StateGraph(RAGState)

        #add nodes
        builder.add_node("retriever",self.nodes.retrieve_docs)
        builder.add_node("responder",self.nodes.generate_answer)

        #set entry point
        builder.set_entry_point("retriever")

        #add edges
        builder.add_edge("retriever","responder")
        builder.add_edge("responder",END)

        #compile graph
        self.graph=builder.compile()
        return self.graph
    
    def run(self,question:str)->dict:
        """
         run the rag workflow

         Args :
         questions :user question

         Returns :
            final state with answer   
        """
        if self.graph is None:
            self.build()
        
        initial_state=RAGState(question=question)
        return self.graph.invoke(initial_state)