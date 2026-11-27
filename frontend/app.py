import os

import requests
import streamlit as st


# Backend API configuration
API_URL = os.getenv(
    "RAG_API_URL",
    "http://127.0.0.1:8000",
)


# Streamlit page configuration
st.set_page_config(
    page_title="Production RAG Platform",
    page_icon="📚",
    layout="wide",
)


# Application heading
st.title("📚 Production RAG Platform")

st.markdown(
    """
    Ask questions about your uploaded documents.
    Answers are generated using document context and include source references.
    """
)


# Sidebar settings
with st.sidebar:
    st.header("Settings")

    top_k = st.slider(
        "Number of chunks to retrieve",
        min_value=1,
        max_value=10,
        value=4,
    )
    
    st.divider()

    st.subheader("Document Upload")

    uploaded_pdf = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
    )

    if st.button("Upload and Index PDF", use_container_width=True):

        if uploaded_pdf is None:
            st.warning("Please select a PDF file first.")

        else:
            try:
                with st.spinner("Uploading and indexing PDF..."):

                    response = requests.post(
                        f"{API_URL}/ingest",
                        files={
                            "file": (
                                uploaded_pdf.name,
                                uploaded_pdf.getvalue(),
                                "application/pdf",
                            )
                        },
                        timeout=180,
                    )

                if response.status_code == 200:
                    result = response.json()

                    st.success("PDF uploaded and indexed successfully!")

                    st.write("Filename:", result["filename"])
                    st.write("Pages processed:", result["pages_processed"])
                    st.write("Chunks added:", result["chunks_added"])
                    st.write("Total indexed vectors:", result["total_vectors"])

                else:
                    error_detail = response.json().get(
                        "detail",
                        "The PDF could not be processed.",
                    )

                    st.error(
                        f"Upload Error ({response.status_code}): {error_detail}"
                    )

            except requests.RequestException:
                st.error("Unable to connect to the backend API.")


    st.divider()

    st.subheader("Backend Status")

    if st.button("Check API Health"):
        try:
            response = requests.get(
                f"{API_URL}/health",
                timeout=5,
            )

            if response.status_code == 200:
                st.success("Backend is healthy.")
            else:
                st.error(f"Backend returned HTTP {response.status_code}.")

        except requests.RequestException:
            st.error("Cannot connect to the backend API.")


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("View source references"):
                for source in message["sources"]:
                    st.write(
                        f"📄 {source['source']} — Page {source['page']}"
                    )


# Question input
question = st.chat_input("Ask a question about your documents...")


if question:
    # Display and save user question
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Call backend API
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating an answer..."):

            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question,
                        "top_k": top_k,
                    },
                    timeout=120,
                )

                if response.status_code == 200:
                    result = response.json()

                    answer = result["answer"]
                    sources = result.get("sources", [])

                    st.markdown(answer)

                    if sources:
                        with st.expander("View source references"):
                            for source in sources:
                                st.write(
                                    f"📄 {source['source']} — "
                                    f"Page {source['page']}"
                                )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )

                else:
                    error_detail = response.json().get(
                        "detail",
                        "The backend could not process your question.",
                    )

                    st.error(
                        f"API Error ({response.status_code}): {error_detail}"
                    )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": f"Error: {error_detail}",
                        }
                    )

            except requests.RequestException as error:
                error_message = (
                    "Unable to connect to the backend API. "
                    "Make sure the FastAPI server is running."
                )

                st.error(error_message)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                    }
                )