
import streamlit as st
import hashlib
from backend import process_pdf, ask_question

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DocuMind AI | PDF Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #FFFFFF;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

.main-title {
    text-align: center;
    font-size: 36px;
    font-weight: 700;
    color: #FFFFFF;
}

.subtitle {
    text-align: center;
    color: #94A3B8;
    font-size: 16px;
}

.feature-card {
    background: #172238;
    border: 1px solid #263650;
    border-radius: 12px;
    padding: 22px;
    min-height: 145px;
}

.feature-card h3 {
    color: #60A5FA;
    font-size: 18px;
}

.feature-card p {
    color: #CBD5E1;
    font-size: 14px;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    width: 100%;
    padding: 10px;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

[data-testid="stChatMessage"] {
    background-color: #172238;
    border-radius: 12px;
    padding: 12px;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding: 25px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "vector_store": None,
    "chat_history": [],
    "pdf_name": None,
    "pdf_hash": None,
    "total_pages": 0,
    "total_chunks": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# SIDEBAR - PDF UPLOAD
# --------------------------------------------------

with st.sidebar:

    st.title("🤖 DocuMind AI")

    st.caption("Your Intelligent PDF Assistant")

    st.divider()

    st.subheader("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload any text-based PDF document."
    )

    if uploaded_file is not None:

        st.info(f"Selected: {uploaded_file.name}")

        if st.button("🚀 Process PDF", use_container_width=True):

            pdf_bytes = uploaded_file.getvalue()
            current_hash = hashlib.md5(pdf_bytes).hexdigest()

            if (
                st.session_state.vector_store is not None
                and st.session_state.pdf_hash == current_hash
            ):
                st.success("This PDF is already processed.")

            else:
                try:
                    with st.spinner(
                        "Reading PDF, generating embeddings and creating vector database..."
                    ):
                        uploaded_file.seek(0)

                        vector_store, total_pages, total_chunks = (
                            process_pdf(uploaded_file)
                        )

                        st.session_state.vector_store = vector_store
                        st.session_state.pdf_name = uploaded_file.name
                        st.session_state.pdf_hash = current_hash
                        st.session_state.total_pages = total_pages
                        st.session_state.total_chunks = total_chunks
                        st.session_state.chat_history = []

                    st.success("PDF processed successfully!")
                    st.rerun()

                except Exception as e:
                    st.error(f"PDF processing failed: {e}")

    st.divider()

    if st.session_state.vector_store is not None:

        st.subheader("Document Information")

        st.write(f"📄 **File:** {st.session_state.pdf_name}")

        st.write(
            f"📑 **Pages:** {st.session_state.total_pages}"
        )

        st.write(
            f"🧩 **Chunks:** {st.session_state.total_chunks}"
        )

        if st.button("🗑️ Remove Document"):

            st.session_state.vector_store = None
            st.session_state.pdf_name = None
            st.session_state.pdf_hash = None
            st.session_state.total_pages = 0
            st.session_state.total_chunks = 0
            st.session_state.chat_history = []

            st.rerun()

    st.divider()

    st.caption("Powered by LangChain, FAISS and Groq")


# --------------------------------------------------
# MAIN PAGE - WELCOME SECTION
# --------------------------------------------------

st.markdown(
    "<div style='text-align:center;font-size:65px;'>🤖</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<h1 class='main-title'>Your documents, understood.</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='subtitle'>Upload your PDF document and interact with it using AI. "
    "Ask questions, find information and get answers with source page references.</p>",
    unsafe_allow_html=True
)

st.write("")


# --------------------------------------------------
# FEATURE CARDS
# --------------------------------------------------

if st.session_state.vector_store is None:

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>📄 PDF Upload</h3>
            <p>Upload your own PDF documents and let AI understand their content.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>🧠 AI Question Answering</h3>
            <p>Ask questions and receive answers based on your uploaded document.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>📚 Source References</h3>
            <p>View the relevant document pages used to generate each answer.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("👈 Upload a PDF from the sidebar to get started.")


# --------------------------------------------------
# ACTIVE DOCUMENT AND CHAT
# --------------------------------------------------

else:

    st.divider()

    st.success(
        f"Active document: {st.session_state.pdf_name}"
    )

    st.caption(
        f"{st.session_state.total_pages} pages · "
        f"{st.session_state.total_chunks} text chunks"
    )

    st.subheader("💬 Chat with your PDF")

    # Display previous messages
    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.write(chat["answer"])

            if chat["sources"]:
                with st.expander("📚 View source references"):

                    seen_pages = set()

                    for source in chat["sources"]:

                        source_key = (
                            source["file"],
                            source["page"]
                        )

                        if source_key in seen_pages:
                            continue

                        seen_pages.add(source_key)

                        st.write(
                            f"**File:** {source['file']} | "
                            f"**Page:** {source['page']}"
                        )

                        st.caption(source["content"])

    # Chat input
    question = st.chat_input(
        "Ask anything about your uploaded PDF..."
    )

    if question:

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            try:
                with st.spinner("Finding the answer..."):

                    answer, sources = ask_question(
                        st.session_state.vector_store,
                        question
                    )

                st.write(answer)

                if sources:

                    with st.expander("📚 View source references"):

                        seen_pages = set()

                        for source in sources:

                            source_key = (
                                source["file"],
                                source["page"]
                            )

                            if source_key in seen_pages:
                                continue

                            seen_pages.add(source_key)

                            st.write(
                                f"**File:** {source['file']} | "
                                f"**Page:** {source['page']}"
                            )

                            st.caption(source["content"])

                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"Unable to generate answer: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    DocuMind AI | Intelligent PDF Question Answering
</div>
""", unsafe_allow_html=True)
