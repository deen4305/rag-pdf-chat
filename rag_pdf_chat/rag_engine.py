from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()

class RAGEngine:
    def __init__(self):
        self.vectorstore = None
        self.qa_chain = None
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )

    def load_pdf(self, pdf_path: str) -> str:
        try:
            # Load PDF
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

            # Split into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = text_splitter.split_documents(documents)

            # Create FAISS vector store
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)

            # Create QA chain
            prompt_template = """Use the following context to answer the question.
If you don't know the answer, say "I don't know based on the provided PDF."

Context: {context}
Question: {question}

Answer:"""

            prompt = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vectorstore.as_retriever(search_kwargs={"k": 3}),
                chain_type_kwargs={"prompt": prompt}
            )

            return f"PDF loaded successfully! {len(chunks)} chunks created."

        except Exception as e:
            return f"Error loading PDF: {str(e)}"

    def ask(self, question: str) -> str:
        try:
            result = self.qa_chain.invoke({"query": question})
            return result["result"]
        except Exception as e:
            return f"Error: {str(e)}"

    def is_ready(self) -> bool:
        return self.qa_chain is not None
