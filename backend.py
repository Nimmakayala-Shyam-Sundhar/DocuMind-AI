
import os
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# Load environment variables from .env
load_dotenv()


# Configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4


# Initialize embedding model
def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# Step 1: Extract text from uploaded PDF
def extract_pdf_text(pdf_file):

    reader = PdfReader(pdf_file)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            document = Document(
                page_content=text,
                metadata={
                    "source": pdf_file.name,
                    "page": page_number
                }
            )

            documents.append(document)

    if not documents:
        raise ValueError(
            "No readable text found in this PDF. "
            "It may be a scanned PDF requiring OCR."
        )

    return documents


# Step 2: Split PDF text into chunks
def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks could be generated.")

    return chunks


# Step 3 and 4: Generate embeddings and create FAISS database
def create_vector_store(chunks):

    embeddings = get_embedding_model()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_store


# Complete PDF processing pipeline
def process_pdf(pdf_file):

    documents = extract_pdf_text(pdf_file)

    chunks = split_documents(documents)

    vector_store = create_vector_store(chunks)

    return vector_store, len(documents), len(chunks)


# Step 5 and 6: Retrieve relevant chunks and generate an answer
def ask_question(vector_store, question):

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Please check your .env file."
        )

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    # Retrieve relevant document chunks
    relevant_docs = vector_store.similarity_search(
        question,
        k=TOP_K
    )

    if not relevant_docs:
        return "I couldn't find relevant information in the PDF.", []

    # Prepare context
    context = "\n\n".join(
        [
            f"Source: {doc.metadata.get('source', 'PDF')}, "
            f"Page: {doc.metadata.get('page', 'Unknown')}\n"
            f"{doc.page_content}"
            for doc in relevant_docs
        ]
    )

    # Initialize Groq LLM
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        api_key=api_key
    )

    # Create prompt
    prompt = f"""
You are a helpful PDF question-answering assistant.

Answer the user's question using ONLY the information
provided in the context below.

Rules:
1. Do not invent information.
2. If the answer is not available in the context,
   clearly say that the information was not found in the PDF.
3. Give clear and understandable answers.
4. Do not use outside knowledge.

Context:
{context}

User Question:
{question}

Answer:
"""

    # Generate answer
    response = llm.invoke(prompt)

    answer = response.content

    # Collect source references
    sources = []

    for doc in relevant_docs:

        source_info = {
            "file": doc.metadata.get("source", "PDF"),
            "page": doc.metadata.get("page", "Unknown"),
            "content": doc.page_content
        }

        sources.append(source_info)

    return answer, sources
