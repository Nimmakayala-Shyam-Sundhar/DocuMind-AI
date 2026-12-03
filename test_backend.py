
from backend import process_pdf, ask_question

# Change this path to your actual PDF location
PDF_PATH = r"D:\projects\PDF_RAG_chatbot\data\tcs.pdf"


def main():

    print("Starting PDF processing...")

    with open(PDF_PATH, "rb") as pdf_file:

        # Process PDF
        vector_store, total_pages, total_chunks = process_pdf(pdf_file)

    print("\nPDF processing completed!")
    print("Total pages:", total_pages)
    print("Total chunks:", total_chunks)

    # Ask a question
    question = input("\nEnter your question: ")

    answer, sources = ask_question(vector_store, question)

    print("\nAnswer:")
    print(answer)

    print("\nSources:")

    for source in sources:
        print("File:", source["file"])
        print("Page:", source["page"])


if __name__ == "__main__":
    main()
