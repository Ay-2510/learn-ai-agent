
from src.rag_pipeline import ask_question


def main():

    print("=" * 55)

    print("       WEEK 5 - RAG KNOWLEDGE ASSISTANT")

    print("=" * 55)

    print("\nAsk questions about your technical documents.")

    print("Type 'exit' to stop.\n")

    while True:

        question = input("\nEnter your question: ").strip()

        if question.lower() in ["exit", "quit"]:

            print("\nThank you for using the assistant!")

            break

        if not question:

            print("Please enter a question.")

            continue

        print("\nSearching documents...")

        result = ask_question(question)

        print("\n" + "=" * 55)

        print("ANSWER")

        print("=" * 55)

        print(result["answer"])

        print("\n" + "=" * 55)

        print("SOURCE DOCUMENTS")

        print("=" * 55)

        if not result["sources"]:

            print("No sources found.")

        else:

            for source in result["sources"]:

                print(
                    f"\nCitation: {source['citation']}"
                )

                print(
                    f"Document: {source['source']}"
                )

                print(
                    f"Page: {source['page']}"
                )

                print(
                    f"Chunk ID: {source['chunk_id']}"
                )

        print("\n" + "=" * 55)


if __name__ == "__main__":

    main()
