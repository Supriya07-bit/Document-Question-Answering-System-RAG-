#Document Question Answering System(RAG)
import os

import streamlit as st  # creates UI
from dotenv import load_dotenv  # loads API Keys
from langchain.chains.retrieval_qa.base import RetrievalQA  # QA pipeline
from langchain.text_splitter import RecursiveCharacterTextSplitter  # Break Document into Chunks
from langchain_community.document_loaders import UnstructuredPDFLoader  # load PDF
from langchain_community.vectorstores import FAISS  # store embeddings
from langchain_huggingface import HuggingFaceEmbeddings  # convert text -> vector
from langchain_openai import ChatOpenAI

# loading .env
load_dotenv()

# title
st.title("Document Question Answering System")

# Creates file upload button
uploaded_files = st.file_uploader("Choose a file", type="PDF", accept_multiple_files=True)
if uploaded_files:

    all_documents = []

    for uploaded_file in uploaded_files:
        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.read())

        loader = UnstructuredPDFLoader(uploaded_file.name)
        documents = loader.load()
        all_documents.extend(documents)

    st.success(f"{len(uploaded_files)} documents loaded successfully!")

    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    docs = text_splitter.split_documents(all_documents)

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    # vector store
    vectorstore = FAISS.from_documents(docs, embeddings)

    # LLM using ChatOpenAI
    llm = ChatOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-3.5-turbo",
        temperature=0
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # qa chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    # question input
    question = st.text_input("Enter Your Question:")

    if question:
        with st.spinner("Processing"):
            result = qa.invoke({"query": question})

            st.write("### Answer:")
            st.write(result["result"])

            # create empty set
            sources = {
                doc.metadata.get("source", "Unknown Source")
                for doc in result["source_documents"]
            }

            # display them
            st.write("### Source Documents:")
            for src in sources:
                st.write(src)
