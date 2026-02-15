# NIST Compliance Assurance Assistant

A Python-based chatbot that analyzes vendor documentation and assesses compliance against NIST security controls using local LLMs via Ollama.

## Overview

This tool helps security teams and compliance officers evaluate vendor security documentation by:
- Answering questions about vendor agreements and policies
- Extracting vendor and customer responsibilities
- Automatically mapping documentation to NIST 800-53 controls
- Generating compliance gap analysis with citations

## Features

- **Document Q&A**: Ask natural language questions about vendor documentation
- **Obligations Extraction**: Identify vendor, customer, and shared responsibilities
- **NIST Compliance Mapping**: Evaluate 11 key NIST controls with automated status assessment
- **Citation Tracking**: All answers include page references to source documents
- **Local LLM Processing**: Uses Ollama for privacy-preserving analysis

## How to Run
pip install langchain-ollama langchain-community langgraph scikit-learn pypdf numpy
pip install -r requirements.txt
ollama pull llama3.2
python chatbot.py
./pdfs/SC.pdf
