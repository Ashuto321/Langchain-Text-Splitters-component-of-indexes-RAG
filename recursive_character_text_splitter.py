from langchain_text_splitters import RecursiveCharacterTextSplitter

text ="""

Artificial Intelligence (AI) is transforming industries across the world. 
From healthcare and finance to education and entertainment, AI systems are 
helping automate tasks, improve decision-making, and enhance user experiences.

Machine Learning is a subset of AI that enables computers to learn patterns 
from data without being explicitly programmed. Deep Learning, a branch of 
Machine Learning, uses neural networks with multiple layers to process complex data.

Natural Language Processing (NLP) allows machines to understand and generate 
human language. Applications such as chatbots, virtual assistants, and translation 
systems rely heavily on NLP techniques.

LangChain is a powerful framework used for building applications with Large 
Language Models (LLMs). It provides tools for prompt management, document loading, 
memory, chains, and agents, making it easier for developers to create AI-powered systems.

Text splitting is an important preprocessing step in Retrieval-Augmented Generation (RAG). 
Large documents are divided into smaller chunks so that embeddings can be created efficiently 
and relevant information can be retrieved quickly during question answering.

"""
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap=0,
)

chunk = splitter.split_text(text)

print(len(chunk))

print(chunk)