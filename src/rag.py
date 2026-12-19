"""
rag.py - The full RAG pipeline: question -> answer.
"""
import sys
import argparse
from src.retrieve import retrieve
from src.generate import generate_answer

def failure_notice(stage, exc):
    """Expose only a coarse error category, never API error bodies or credentials."""
    message = str(exc).lower()
    if "google_api_key" in message or "api key" in message or "api_key" in message:
        reason = "check API credentials"
    elif "429" in message or "quota" in message:
        reason = "provider quota"
    elif "404" in message:
        reason = "model or resource unavailable"
    elif "400" in message:
        reason = "provider rejected request"
    else:
        reason = "service unavailable"
    return f"{stage} unavailable ({reason})."


def ask(question: str, top_k: int = 5, *, allow_fallback: bool = False) -> dict:
    """
    Accepts a user question, retrieves relevant documents, 
    and generates an answer. Returns a dict with question, answer, and sources.
    """
    question = question.strip()
    if not question or len(question) > 4000:
        raise ValueError("Enter a question between 1 and 4000 characters.")
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10")
    from src.excerpts import excerpts, search
    try:
        retrieved_docs = retrieve(question, top_k=top_k)
    except Exception as exc:
        if not allow_fallback:
            raise
        result = excerpts(question, search(question, top_k), "keyword")
        result["notice"] = failure_notice("Retrieval", exc)
        return result
    
    if not retrieved_docs:
        return {
            "question": question,
            "answer": "I don't know (No relevant documents found).",
            "sources": []
        }
        
    try:
        answer = generate_answer(question, retrieved_docs)
        if not answer or not answer.strip():
            raise ValueError("The model returned an empty answer.")
    except Exception as exc:
        if not allow_fallback:
            raise
        result = excerpts(question, retrieved_docs, "vector_excerpts")
        result["notice"] = failure_notice("Generation", exc)
        return result
    
    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_docs
    }

def main():
    parser = argparse.ArgumentParser(description="Query the feedback-rag pipeline.")
    parser.add_argument("question", type=str, nargs="?", help="The question to ask about the reviews")
    args = parser.parse_args()

    if args.question:
        # Single query mode
        print(f"\nQuestion: {args.question}")
        print("Retrieving and generating answer...\n")
        result = ask(args.question)
        
        print(f"Answer:\n{result['answer']}\n")
        print("Sources:")
        for i, source in enumerate(result['sources'], 1):
            print(f"[{i}] {source['metadata']['Summary']} (Score: {source['metadata']['Score']}/5)")
    else:
        # Interactive loop
        print("Welcome to feedback-rag! (Type 'exit' or 'quit' to end)")
        while True:
            try:
                question = input("\nQ: ")
                if question.strip().lower() in ['exit', 'quit']:
                    break
                if not question.strip():
                    continue
                    
                result = ask(question)
                print(f"\nA: {result['answer']}")
                print("\nSources:")
                for i, source in enumerate(result['sources'], 1):
                    print(f"[{i}] {source['metadata']['Summary']} (Score: {source['metadata']['Score']}/5)")
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")

if __name__ == "__main__":
    main()
