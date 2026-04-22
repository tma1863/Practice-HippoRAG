import os
import json
import logging
from typing import List

from src.hipporag.StandardRAG import StandardRAG

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_docs_from_jsonl(filepath: str) -> List[str]:
    """Load documents from a JSONL file, formatting each as 'title\ntext'."""
    docs = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line.strip())
            title = entry.get("title", "")
            text = entry.get("text", "")
            docs.append(f"{title}\n{text}")
    return docs


def main():
    logging.basicConfig(level=logging.INFO)

    # Load documents from the input JSONL file
    input_path = "hipporag_input.jsonl"
    docs = load_docs_from_jsonl(input_path)
    print(f"Loaded {len(docs)} documents from {input_path}")

    # Configuration
    save_dir = "outputs/rag_test"
    llm_model_name = "gpt-4o-mini"
    embedding_model_name = "text-embedding-3-small"

    # Initialize StandardRAG (plain RAG, no knowledge graph)
    rag = StandardRAG(
        save_dir=save_dir,
        llm_model_name=llm_model_name,
        embedding_model_name=embedding_model_name,
    )

    # Index documents
    rag.index(docs=docs)

    # Interactive QA chat loop
    print("\n" + "=" * 80)
    print("Interactive RAG QA Chat")
    print("Type your question and press Enter. Type 'quit' or 'exit' to stop.")
    print("=" * 80)

    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        results, responses, metadata = rag.rag_qa(queries=[query])
        result = results[0]

        print(f"\nAssistant: {result.answer}")
        print(f"  (Retrieved {len(result.docs)} documents)")
        print("-" * 60)


if __name__ == "__main__":
    main()
