import os
import urllib.request
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def clean_pdf_text(text: str) -> str:
    """
    Cleans up spaced-out text from Canva PDFs.
    Detects if characters in words are separated by single spaces and
    reconstructs them by splitting on double spaces and removing single spaces.
    """
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            cleaned_lines.append("")
            continue
            
        # Split by single spaces to calculate average token length
        tokens = [t for t in line_stripped.split(" ") if t]
        if not tokens:
            cleaned_lines.append("")
            continue
            
        avg_len = sum(len(t) for t in tokens) / len(tokens)
        
        # If average token length is small (< 1.8), characters are spaced-out
        if avg_len < 1.8:
            # Split by double spaces to get the individual words
            parts = line_stripped.split("  ")
            cleaned_parts = []
            for part in parts:
                part_clean = part.replace(" ", "")
                if part_clean:
                    cleaned_parts.append(part_clean)
            cleaned_lines.append(" ".join(cleaned_parts))
        else:
            cleaned_lines.append(line_stripped)
            
    return "\n".join(cleaned_lines)

def main():
    # 1. Target the uploaded PDF file
    pdf_filename = "VidMart-BriefProposalbyUjjwalitTechnologies (1).pdf"
    if not os.path.exists(pdf_filename):
        raise FileNotFoundError(f"Please make sure '{pdf_filename}' exists in the current directory.")
    else:
        print(f"[OK] Found PDF file: '{pdf_filename}'")

    # 2. Parse PDF
    print("\nParsing PDF...")
    loader = PyPDFLoader(pdf_filename)
    raw_pages = loader.load()
    print(f"[OK] Loaded {len(raw_pages)} pages.")

    # Apply text cleaning for spaced-out Canva text
    print("Cleaning extracted PDF text...")
    cleaned_pages = []
    for page in raw_pages:
        page.page_content = clean_pdf_text(page.page_content)
        cleaned_pages.append(page)
    print("[OK] PDF text cleaned successfully.")

    # 3. Chunk text
    print("\nSplitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        length_function=len
    )
    chunks = text_splitter.split_documents(cleaned_pages)
    print(f"[OK] Split into {len(chunks)} chunks.")

    # 4. Generate Embeddings and load into ChromaDB
    print("\nInitializing local embeddings and ChromaDB (may take a moment)...")
    embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    db_directory = "./chroma_db"
    if os.path.exists(db_directory):
        shutil.rmtree(db_directory)
        
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings_model,
        persist_directory=db_directory
    )
    print("[OK] ChromaDB vector database created.")

    # 5. Interactive Query Loop
    print("\n==========================================================")
    print("Vector database is ready! You can now ask questions about the PDF.")
    print("Type 'exit' or 'quit' or press Enter to close.")
    print("==========================================================")
    
    while True:
        try:
            query = input("\nAsk a question: ").strip()
        except KeyboardInterrupt:
            print("\nExiting search. Goodbye!")
            break
            
        if not query or query.lower() in ['exit', 'quit']:
            print("Exiting search. Goodbye!")
            break
            
        print(f"[SEARCH] Searching vector store for: '{query}'...")
        results = vector_store.similarity_search_with_relevance_scores(query, k=2)
        
        print("\n" + "=" * 50)
        for idx, (doc, score) in enumerate(results):
            print(f"[RESULT {idx + 1}] (Relevance Score: {score:.4f}):")
            print(f"Source Page: {doc.metadata.get('page', 0) + 1}")
            print(f"Content:\n{doc.page_content.strip()}")
            print("-" * 50)
        print("=" * 50)

if __name__ == "__main__":
    main()
