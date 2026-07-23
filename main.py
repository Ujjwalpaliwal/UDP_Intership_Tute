import os
import sys
import subprocess

def main():
    print("=================================================================")
    print("       RAG Tutorial: PDF Data Parsing & Vector Search            ")
    print("=================================================================")
    print("\nTo explore this project, you have two options:\n")
    print("1. Open the Jupyter Notebook (Recommended for learning):")
    print("   -> Open 'rag_tutorial.ipynb' directly in VS Code.")
    print("   -> Or run: uv run --with jupyter jupyter notebook")
    print("")
    print("2. Run the quick command-line verification script:")
    print("   -> run: .venv\\Scripts\\python verify.py")
    print("=================================================================\n")
    
    # Check if virtual env exists
    if not os.path.exists(".venv"):
        print("[WARNING] Local virtual environment (.venv) was not found.")
        print("To set it up, run:")
        print("  uv venv --python 3.13")
        print("  uv pip install langchain langchain-community pypdf chromadb sentence-transformers ipykernel")
        return

    # Check if verify.py exists
    if os.path.exists("verify.py"):
        run_now = input("Would you like to execute 'verify.py' right now? (y/n): ").strip().lower()
        if run_now == 'y':
            print("\nExecuting RAG pipeline verification...")
            python_bin = os.path.join(".venv", "Scripts", "python.exe") if os.name == 'nt' else os.path.join(".venv", "bin", "python")
            subprocess.run([python_bin, "verify.py"])
        else:
            print("Skipped execution. Happy coding!")
    else:
        print("File 'verify.py' not found.")

if __name__ == "__main__":
    main()
