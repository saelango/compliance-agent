import os
import logging
import time
from langchain_ollama import ChatOllama
from typing import TypedDict, List, Dict, Optional
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

logging.getLogger("pypdf").setLevel(logging.ERROR)

# ==============================
# NIST CONTROL SUBSET
# ==============================

NIST_CONTROLS = {
    "AC-1": {
        "name": "Access Control Policy and Procedures",
        "keywords": ["access control policy", "access control procedures", "security policy", "access management policy"]
    },
    "AC-2": {
        "name": "Account Management",
        "keywords": ["account management", "user account", "account creation", "account provisioning", "user provisioning"]
    },
    "AC-6": {
        "name": "Least Privilege",
        "keywords": ["least privilege", "role-based", "minimum necessary", "privilege escalation", "role-based access"]
    },
    "IA-2": {
        "name": "Identification and Authentication",
        "keywords": ["authentication", "identity verification", "multi-factor", "MFA", "credential"]
    },
    "AU-2": {
        "name": "Audit Events",
        "keywords": ["audit logs", "audit events", "logging", "log events", "audit trail"]
    },
    "AU-6": {
        "name": "Audit Review, Analysis, and Reporting",
        "keywords": ["log review", "monitoring", "analysis", "log analysis", "security monitoring"]
    },
    "IR-1": {
        "name": "Incident Response Policy and Procedures",
        "keywords": ["incident response policy", "incident management", "incident procedures", "security incident"]
    },
    "IR-6": {
        "name": "Incident Reporting",
        "keywords": ["incident reporting", "breach notification", "report incidents", "security breach"]
    },
    "CP-2": {
        "name": "Contingency Plan",
        "keywords": ["contingency plan", "business continuity", "backup", "disaster recovery plan"]
    },
    "CP-4": {
        "name": "Contingency Plan Testing",
        "keywords": ["contingency testing", "disaster recovery testing", "backup testing", "recovery test"]
    },
    "PL-2": {
        "name": "System Security Plan",
        "keywords": ["system security plan", "security documentation", "SSP", "security architecture"]
    }
}

# ==============================
# GRAPH STATE
# ==============================

class GraphState(TypedDict):
    question: str
    context_chunks: List[Dict]  # Changed to include metadata
    answer: str
    compliance_matrix: List[Dict]
    query_type: str  # qa, compliance, or obligations

# ==============================
# DOCUMENT INGESTION
# ==============================

def load_pdf_chunks(pdf_path):
    """Load PDF and split into chunks with metadata"""
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(docs)
    
    # Return chunks with metadata for citations
    return [
        {
            "content": chunk.page_content,
            "page": chunk.metadata.get("page", "unknown"),
            "source": chunk.metadata.get("source", pdf_path)
        }
        for chunk in chunks
    ]

# ==============================
# TF-IDF RETRIEVAL
# ==============================

def build_vector_index(chunks):
    """Build TF-IDF index from chunk contents"""
    chunk_texts = [c["content"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    matrix = vectorizer.fit_transform(chunk_texts)
    return vectorizer, matrix

def retrieve_relevant_chunks(query, chunks, vectorizer, matrix, top_k=5):
    """Retrieve most relevant chunks with metadata"""
    chunk_texts = [c["content"] for c in chunks]
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, matrix).flatten()
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    return [chunks[i] for i in top_indices]

# ==============================
# LLM SETUP
# ==============================

def get_llm():
    try:
        llm = ChatOllama(
            model="llama3.2",
            temperature=0.1,
            num_predict=800
        )
        return llm
    except Exception as e:
        print(f"Error initializing Ollama: {e}")
        print("Make sure Ollama is installed and running, and you've pulled a model:")
        print("  ollama pull llama3.2")
        raise

# ==============================
# GRAPH NODES
# ==============================

def retrieve_node(state: GraphState):
    """Retrieve relevant document chunks"""
    relevant = retrieve_relevant_chunks(
        state["question"],
        all_chunks,
        tfidf_vectorizer,
        tfidf_matrix,
        top_k=15  # Get more chunks for better context
    )
    return {"context_chunks": relevant}

def qa_node(state: GraphState):
    """Answer questions using LLM with retrieved context"""
    llm = get_llm()
    
    # Format context with citations
    context_with_citations = []
    for i, chunk in enumerate(state["context_chunks"]):
        context_with_citations.append(
            f"[Document {i+1}, Page {chunk['page']}]\n{chunk['content']}"
        )
    
    context_str = "\n\n".join(context_with_citations)
    
    prompt = f"""You are analyzing vendor documentation. Answer the question based ONLY on the provided context.

    Context from documents:
    {context_str}

    Question: {state['question']}

    Instructions:
    - Provide a clear, direct answer
    - Include specific citations like [Document X, Page Y]
    - If the information is not in the context, say so
    - Do not make assumptions or add information not present in the documents

    Answer:"""

    try:
        response = llm.invoke(prompt)
        answer = response.content if hasattr(response, 'content') else str(response)
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"Error generating answer: {str(e)}\n\nRetrieved context:\n{context_str[:1000]}..."}

def obligations_node(state: GraphState):
    """Extract vendor obligations and responsibilities"""
    llm = get_llm()
    
    # Use all relevant chunks for obligations
    context_str = "\n\n".join([
        f"[Page {chunk['page']}]\n{chunk['content']}" 
        for chunk in state["context_chunks"]
    ])
    
    prompt = f"""Analyze the following vendor documentation and extract:
1. Vendor responsibilities
2. Customer responsibilities  
3. Shared responsibilities
4. Security obligations
5. Any timelines or conditions

Context:
{context_str}

Format your response as a structured list with citations. For example:

**Vendor Responsibilities:**
- Item [Page X]
- Item [Page Y]

**Customer Responsibilities:**
- Item [Page Z]

Provide only factual information found in the documents.

Extraction:"""

    try:
        response = llm.invoke(prompt)
        answer = response.content if hasattr(response, 'content') else str(response)
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"Error extracting obligations: {str(e)}"}

def compliance_node(state: GraphState):
    """Evaluate NIST compliance with LLM assistance"""
    llm = get_llm()
    matrix = []
    
    full_text = " ".join([c["content"] for c in all_chunks]).lower()
    
    total_controls = len(NIST_CONTROLS)
    print(f"\n🔍 Evaluating {total_controls} NIST controls...")
    
    for idx, (control_id, control_info) in enumerate(NIST_CONTROLS.items(), 1):
        print(f"  [{idx}/{total_controls}] Checking {control_id}...", end=" ", flush=True)
        control_name = control_info["name"]
        keywords = control_info["keywords"]
        
        # Find relevant chunks for this control
        control_chunks = []
        for chunk in all_chunks:
            chunk_lower = chunk["content"].lower()
            if any(keyword in chunk_lower for keyword in keywords):
                control_chunks.append(chunk)
        
        # Get top 3 most relevant chunks
        if control_chunks:
            control_chunks = control_chunks[:3]
        else:
            control_chunks = all_chunks[:2]  # Fallback to general chunks
        
        # Build context for LLM evaluation (limit to 1500 chars per chunk)
        context_str = "\n\n".join([
            f"[Page {chunk['page']}]\n{chunk['content'][:1500]}" 
            for chunk in control_chunks
        ])
        
        # Use LLM to evaluate compliance with shorter prompt
        prompt = f"""Evaluate NIST {control_id} - {control_name}

Keywords: {', '.join(keywords[:5])}

Excerpts:
{context_str}

Respond:
STATUS: Pass/Partial/Fail
OWNERSHIP: Vendor/Customer/Shared
EVIDENCE: Key quote
GAP: Gap description or "None"

Evaluation:"""

        try:
            start_time = time.time()
            response = llm.invoke(prompt)
            elapsed = time.time() - start_time
            result = response.content if hasattr(response, 'content') else str(response)
            
            print(f"✓ ({elapsed:.1f}s)")  # Success indicator with timing
            
            # Parse LLM response
            status = "Fail"
            ownership = "Unknown"
            evidence = ["No evidence found"]
            gap = "Unable to determine compliance"
            
            for line in result.split('\n'):
                if line.startswith("STATUS:"):
                    status = line.split(":", 1)[1].strip()
                elif line.startswith("OWNERSHIP:"):
                    ownership = line.split(":", 1)[1].strip()
                elif line.startswith("EVIDENCE:"):
                    evidence = [line.split(":", 1)[1].strip()]
                elif line.startswith("GAP:"):
                    gap = line.split(":", 1)[1].strip()
            
            # Add citations from chunks
            citations = [f"Page {chunk['page']}" for chunk in control_chunks[:2]]
            
            matrix.append({
                "Control ID": control_id,
                "Control Requirement": control_name,
                "Status": status,
                "Control Ownership": ownership,
                "Evidence": evidence,
                "Citation": ", ".join(citations) if citations else "No specific citation",
                "Gap Analysis": gap
            })
            
        except Exception as e:
            print("✗")  # Failure indicator
            # Fallback to simple keyword matching if LLM fails
            keyword_matches = sum(1 for kw in keywords if kw in full_text)
            status = "Pass" if keyword_matches >= 2 else "Partial" if keyword_matches == 1 else "Fail"
            
            matrix.append({
                "Control ID": control_id,
                "Control Requirement": control_name,
                "Status": status,
                "Control Ownership": "Unknown",
                "Evidence": [f"Keyword matches: {keyword_matches}"],
                "Citation": "Various pages",
                "Gap Analysis": f"LLM evaluation failed: {str(e)}"
            })
    
    return {"compliance_matrix": matrix}

# ==============================
# ROUTER
# ==============================

def router(state: GraphState):
    """Route to appropriate agent based on query"""
    question_lower = state["question"].lower()
    
    if any(word in question_lower for word in ["compliance", "nist", "control", "gap"]):
        return "compliance"
    elif any(word in question_lower for word in ["obligation", "responsibilit", "vendor", "customer"]):
        return "obligations"
    else:
        return "qa"

# ==============================
# MAIN
# ==============================

def main():
    print("=" * 60)
    print("NIST Compliance Assurance Assistant")
    print("=" * 60)

    pdf_path = input("\nEnter path to vendor document PDF: ").strip()
    
    if not os.path.exists(pdf_path):
        print(f"Error: File not found: {pdf_path}")
        return
    
    print("\n📄 Loading document...")
    
    global all_chunks, tfidf_vectorizer, tfidf_matrix
    
    all_chunks = load_pdf_chunks(pdf_path)
    print(f"✓ Loaded {len(all_chunks)} document chunks")
    
    print("🔍 Building retrieval index...")
    tfidf_vectorizer, tfidf_matrix = build_vector_index(all_chunks)
    print("✓ Index built")
    
    # Build graph
    builder = StateGraph(GraphState)
    
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("qa", qa_node)
    builder.add_node("obligations", obligations_node)
    builder.add_node("compliance", compliance_node)
    
    builder.set_entry_point("retrieve")
    
    builder.add_conditional_edges(
        "retrieve",
        router,
        {
            "qa": "qa",
            "obligations": "obligations",
            "compliance": "compliance"
        }
    )
    
    builder.add_edge("qa", END)
    builder.add_edge("obligations", END)
    builder.add_edge("compliance", END)
    
    graph = builder.compile()
    
    print("\n✅ System Ready!")
    print("\nExample queries:")
    print("  - What is this agreement about?")
    print("  - What are the vendor's security obligations?")
    print("  - compliance (for full NIST evaluation)")
    print("  - Does the vendor meet incident response requirements?")
    print("\nType 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()
        
        if not question:
            continue
        
        if question.lower() == "exit":
            print("Goodbye!")
            break
        
        print("\n⏳ Processing...")
        
        try:
            result = graph.invoke({"question": question})
            
            if "compliance_matrix" in result and result["compliance_matrix"]:
                print("\n" + "=" * 60)
                print("NIST COMPLIANCE MATRIX")
                print("=" * 60 + "\n")
                
                for item in result["compliance_matrix"]:
                    print(f"🔹 {item['Control ID']}: {item['Control Requirement']}")
                    print(f"   Status: {item['Status']}")
                    print(f"   Ownership: {item['Control Ownership']}")
                    print(f"   Evidence: {item['Evidence'][0][:300]}...")
                    print(f"   Citation: {item['Citation']}")
                    print(f"   Gap: {item['Gap Analysis']}")
                    print("-" * 60)
            else:
                print("\n" + "=" * 60)
                print("ANSWER")
                print("=" * 60)
                print(result.get("answer", "No answer generated"))
                print("-" * 60)
                
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            print("Make sure Ollama is running and you have a model pulled:")
            print("  ollama pull llama3.2")

if __name__ == "__main__":
    main()
