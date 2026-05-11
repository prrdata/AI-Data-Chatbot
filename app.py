import streamlit as st
import pandas as pd

from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_community.llms import Ollama

st.title("📊 AI CSV Chatbot")

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file:

    # Read CSV
    df = pd.read_csv(uploaded_file)

    st.write("## Preview")
    st.dataframe(df.head())

    # Load local AI model
    llm = Ollama(model="llama3")

    # Create AI agent
    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        allow_dangerous_code=True
    )

    # User question
    question = st.text_input(
        "Ask a question about your data"
    )

    if question:

        with st.spinner("Thinking..."):
            response = agent.run(question)

        st.write("## Answer")
        st.write(response)