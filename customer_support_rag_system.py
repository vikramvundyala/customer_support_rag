from datasets import load_dataset
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from cross_encoder_reranker import CrossEncoderReranker
from document_summarizer import DocumentSummarizer
from hybrid_retriever import HybridRetriever
from judge_model import JudgeModel
from semantic_repacker import SemanticRepacker

class CustomerSupportRagSystem:
    def __init__(self):
        self.embedder = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2"
        )
        self.vector_db = None
        self.retriever = None
        self.train_data = None
        self.lc_docs = None
        self.re_ranker = CrossEncoderReranker()
        self.rePacker = SemanticRepacker(self.embedder)
        llm=self.set_llm()
        self.summarizer = DocumentSummarizer(llm)
        self.judge_model = JudgeModel(llm)


    def chunk_documents(self, documents):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=40,
            separators=["\n\n", "\n", ".", " ", ""]
        )

        chunked_docs = []

        for doc in documents:
            splits = splitter.split_text(doc.page_content)

            for i, chunk in enumerate(splits):
                chunked_docs.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            **doc.metadata,
                            "chunk_id": i
                        }
                    )
                )

        return chunked_docs


    # -----------------------------
    # Load Dataset
    # -----------------------------
    def loadData(self):
        self.train_data = load_dataset("galileo-ai/ragbench", "delucionqa", split="train")
        print(self.train_data.column_names)

        documents = [row["documents"] for row in self.train_data]
        all_doc_strings = [doc_str for doc_list in documents for doc_str in doc_list]
        self.lc_docs = [Document(page_content=doc_str) for doc_str in all_doc_strings]

        return self.lc_docs

    # -----------------------------
    # Save FAISS
    # -----------------------------
    def saveToVectorDb(self):
        # CREATE NEW VECTOR DB IF DOES NOT EXIST
        chunked_docs = self.chunk_documents(self.lc_docs)
        self.vector_db = FAISS.from_documents(chunked_docs, self.embedder)
        # self.vector_db = FAISS.from_documents(self.lc_docs, self.embedder)
        self.vector_db.save_local("faiss_index")
        # self.retriever = self.vector_db.as_retriever(search_k=5)

    # -----------------------------
    # Load FAISS
    # -----------------------------
    def loadFromVectorDb(self):
        self.vector_db = FAISS.load_local(
            "faiss_index",
            self.embedder,
            allow_dangerous_deserialization=True
        )
        # self.retriever = self.vector_db.as_retriever(search_k=5)

    # -----------------------------
    # LLM
    # -----------------------------
    def set_llm(self):
        load_dotenv()
        # return ChatOpenAI(
        #     model_name="gpt-3.5-turbo",
        #     temperature=0.5,
        #     api_key=os.getenv("OPENAI_API_KEY"),
        # )
        return ChatGroq(
            model="llama-3.1-8b-instant",   # or mixtral-8x7b
            temperature=0.5,
            api_key=os.getenv("GROQ_API_KEY"),
        )

    # -----------------------------
    # Format docs
    # -----------------------------
    def format_docs(self, docs: list[Document]) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    # -----------------------------
    # RAG Chain
    # -----------------------------
    def setup_rag_chain(self):
        template = """Answer the question based ONLY on the following context:

                    {context}

                    Question: {question}
                    """
        prompt = ChatPromptTemplate.from_template(template)

        rag_chain = (
                RunnableParallel(
                    initial_docs=lambda x: self.retriever.get_relevant_documents(x),        # retrieved docs
                    question=RunnablePassthrough()  # original question
                )
                |
                RunnableParallel(
                    reranked=lambda x: self.re_ranker.reRank(
                        x["question"],
                        x["initial_docs"],
                        top_k=5
                    ),
                    question=lambda x: x["question"]
                )
                |
                RunnableParallel(
                    repacked=lambda x: self.rePacker.repack(x["reranked"]),
                    question=lambda x: x["question"]
                )
                |
                RunnableParallel(
                    context=lambda x: self.summarizer.query_focused(
                        docs=x["repacked"],
                        query=x["question"]
                    ),
                    question=lambda x: x["question"],
                    repacked=lambda x: x["repacked"],
                )
                |
                RunnableParallel(
                    answer=(
                            RunnablePassthrough.assign(
                                context=lambda x: x["context"]
                            )
                            | prompt
                            | self.set_llm()
                            | StrOutputParser()
                    ),
                    context=lambda x: x["context"],
                    question=lambda x: x["question"],
                    repacked=lambda x: x["repacked"],
                )
                |
                RunnableParallel(
                    judged=lambda x: self.judge_model.judge(
                        query=x["question"],
                        docs=x["repacked"],
                        answer=x["answer"]
                    ),
                    answer=lambda x: x["answer"],
                    context=lambda x: x["context"]
                )
        )
        return rag_chain

    def query_classifier(self, query, threshold=1.0):
        doc, score = self.vector_db.similarity_search_with_score(query, k=1)[0]
        return score < threshold


    def answer(self, query):
        # Step 1: classify
        needs_retrieval = self.query_classifier(query)

        if needs_retrieval:
            print("→ Classifier: Retrieval needed")
            rag_chain = self.setup_rag_chain()
            return rag_chain.invoke(query)

        # no retrieval needed
        print("→ Classifier: No retrieval")
        llm = self.set_llm()
        return llm.invoke(query).content


    # -----------------------------
    # MAIN PIPELINE
    # -----------------------------
    def main(self):

        print(" Loading dataset...")
        self.loadData()

        # Create if not exists, else load
        if os.path.exists("faiss_index"):
            print(" Loading existing FAISS DB...")
            self.loadFromVectorDb()
        else:
            print(" Creating new FAISS DB...")
            self.saveToVectorDb()

        self.retriever = HybridRetriever(
            documents=self.lc_docs,
            vector_db=self.vector_db,
            embedder=self.embedder,
            k=5,
            alpha=0.5
        )

        query = self.train_data[0]["question"]
        expected_answer = self.train_data[0]["response"]

        answer_result_1 = self.answer(query)

        print("\n====================================")
        print(" QUESTION:", query)
        if isinstance(answer_result_1, dict):
            print(" MODEL ANSWER:", answer_result_1["answer"])
            print(" Response:", answer_result_1)
            print(" expected_answer ", expected_answer)
        else:
            print(" MODEL ANSWER:", answer_result_1)
            print(" Response:", answer_result_1)
        print("====================================\n")


        # print("\n====================================")
        # query = "java vs scala"
        # answer_result_2 = self.answer(query)
        # print(" QUESTION:", query)
        # if isinstance(answer_result_2, dict):
        #     print(" MODEL ANSWER:", answer_result_2["answer"])
        #     print(" Response:", answer_result_2)
        # else:
        #     print(" MODEL ANSWER:", answer_result_2)
        #     print(" Response:", answer_result_2)
        # print("====================================\n")