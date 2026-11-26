import os
import tempfile
import streamlit as st

from modules.rag_engine import RAGEngine
from modules.embeddings import EmbeddingModel


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Multi-Document RAG Assistant",
    page_icon="📚",
    layout="wide"
)
# APPLICATION PASSWORD PROTECTION

def check_password():

    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if st.session_state.authenticated:
        return True

    st.title("🔐 Multi-Document RAG Assistant")

    password = st.text_input(
        "Enter application password",
        type="password"
    )

    if st.button("Login"):
        if password == st.secrets["APP_PASSWORD"]:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password.")

    return False


if not check_password():
    st.stop()


# SHARED EMBEDDING MODEL

@st.cache_resource
def initialize_embedding_model():
    return EmbeddingModel()


# SESSION-SPECIFIC RAG ENGINE

if "rag_engine" not in st.session_state:

    try:
        embedding_model = initialize_embedding_model()

        st.session_state.rag_engine = RAGEngine(
            embedding_model=embedding_model
        )

    except Exception as e:
        st.error(f"Unable to initialize AI system: {e}")
        st.stop()


rag = st.session_state.rag_engine


# APPLICATION HEADER

st.title("📚 Multi-Document RAG Assistant")

st.write(
    "Upload multiple PDF or Word documents and ask questions "
    "using an AI-powered Retrieval-Augmented Generation system."
)

st.caption(
    "Upload documents, retrieve relevant information, "
    "and generate answers with source references."
)

st.divider()


# DOCUMENT UPLOAD SECTION

st.sidebar.header("📂 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or Word documents",
    type=["pdf", "docx"],
    accept_multiple_files=True
)


if st.sidebar.button("Process Documents", type="primary"):

    if uploaded_files:

        total_chunks = 0
        successful_files = 0

        with st.spinner("Processing your documents..."):

            for uploaded_file in uploaded_files:

                suffix = os.path.splitext(
                    uploaded_file.name
                )[1].lower()

                file_path = None

                try:

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=suffix
                    ) as temp_file:

                        temp_file.write(
                            uploaded_file.getbuffer()
                        )

                        file_path = temp_file.name

                    chunks = rag.add_document(
                        file_path,
                        source_name=uploaded_file.name
                    )

                    if chunks > 0:

                        total_chunks += chunks
                        successful_files += 1

                        st.sidebar.success(
                            f"Processed: {uploaded_file.name}"
                        )

                    else:

                        st.sidebar.warning(
                            f"No text extracted: {uploaded_file.name}"
                        )

                except Exception as e:

                    st.sidebar.error(
                        f"Error processing {uploaded_file.name}: {e}"
                    )

                finally:

                    if file_path and os.path.exists(file_path):
                        os.remove(file_path)

        st.sidebar.success(
            f"Successfully processed {successful_files} documents."
        )

        st.sidebar.info(
            f"Total chunks created: {total_chunks}"
        )

    else:

        st.sidebar.warning(
            "Please upload documents first."
        )


# QUESTION ANSWERING SECTION

st.subheader("💬 Ask Your Documents")

question = st.text_input(
    "Enter your question:",
    placeholder="What is Artificial Intelligence?"
)


if st.button("Generate Answer", type="primary"):

    if question.strip():

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                result = rag.ask_question(question)

            st.subheader("🤖 AI Answer")

            st.write(result["answer"])

            st.subheader("📖 Source References")

            if result["sources"]:

                for source in result["sources"]:

                    st.write(
                        f"**Document:** {source['source']}"
                    )

                    st.write(
                        f"**Page:** {source['page']}"
                    )

                    st.write(
                        f"**Similarity Score:** {source['score']}"
                    )

                    st.divider()

            else:

                st.info("No source references available.")

        except Exception as e:

            st.error(
                f"Unable to generate answer: {e}"
            )

    else:

        st.warning("Please enter a question.")


# FOOTER

st.divider()

st.caption(
    "Developed using Retrieval-Augmented Generation (RAG), "
    "Sentence Transformers, FAISS and Groq AI."
)