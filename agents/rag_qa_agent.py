from core.tools import rag_query


class RAGQAAgent:
    def answer(self, query, index, documents, llm=None):
        return rag_query(
            query=query,
            index=index,
            documents=documents,
            llm=llm,
            top_k=3,
        )
