import os
import streamlit as st
from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_classic.prompts import MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory



st.title("SHU AI ASSISTANT")
session_id = st.text_input("Session ID", value="default_session")
input=st.text_input("Ask your question related to SHU")
api_key=os.getenv("GROQ_API_KEY")
model="openai/gpt-oss-20b"
embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
groq_model=ChatGroq(api_key=api_key,model=model)

def  load_and_store():
    loader=PyPDFLoader('SHU knowledge base.pdf')
    docs=loader.load()
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=500)
    documents=text_splitter.split_documents(docs)
    vector_store=FAISS.from_documents(documents=documents,embedding=embeddings)
    return vector_store

def build_rag_chain(retriever):
    contextualize_q_system_prompt="""
    use the chat history to answer the user questions which might be 
    related to the context presented in th chat history.
    remove any unwanted symbols or HTML tags presented in the context.

    """

    contextualize_q_prompt=ChatPromptTemplate.from_messages([

        ("system",contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human","{input}"),


    ])

    history_aware_retriever=create_history_aware_retriever(groq_model,retriever,contextualize_q_prompt)


    system_message="""
    You are an helpful ai assistant for sheffield hallam university students.
    Answer the student queries from the knowledge base provided.
    If you don't know the answer jsut simply say i don't know or 
    question out of context. Remove any unwanted symbols or HTML tags in the context.
    "\n\n" \
    "{context}

    """

    prompt_template=ChatPromptTemplate.from_messages([
        ("system", system_message),
        MessagesPlaceholder("chat_history"),
        ("human","{input}"),]
    )   


    chain=create_stuff_documents_chain(llm=groq_model,prompt=prompt_template)
    rag_chain=create_retrieval_chain(retriever=history_aware_retriever,combine_docs_chain=chain)
    return rag_chain

def get_session_history(session:str)->BaseChatMessageHistory:
    if session not in st.session_state.store:
        st.session_state.store[session]=ChatMessageHistory()
    return st.session_state.store[session]




if "store" not in st.session_state:
    st.session_state.store = {}

if input:

    if "vector_store" not in st.session_state:
        st.session_state.vector_store=load_and_store()

    retriever=st.session_state.vector_store.as_retriever()
    
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain=build_rag_chain(retriever)

    conversational_rag_chain=RunnableWithMessageHistory(
        st.session_state.rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

    session_history=get_session_history(session_id)

    response = conversational_rag_chain.invoke(
    {"input": input},
    config={"configurable": {"session_id": session_id}},
    )

    st.write(response["answer"])
    with st.expander(" Chat History"):
        for msg in session_history.messages:
            st.markdown(f"{msg.type.title()}:{msg.content}")

