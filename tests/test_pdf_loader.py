import pymupdf
from app.pdf_loader import extract_text_from_pdf

# Create a sample PDF for testing
pdf_path = "documents/sample.pdf"

document = pymupdf.open()

# Page 1
page1 = document.new_page()
page1.insert_text(
    (50, 50), "Artificial Intelligence is transforming modern businesses."
)

# Page 2
page2 = document.new_page()
page2.insert_text(
    (50, 50),
    "Retrieval Augmented Generation uses external documents "
    "to improve the accuracy of AI responses.",
)

document.save(pdf_path)
document.close()


# Extract text from the PDF
result = extract_text_from_pdf(pdf_path)


# Display extracted data
for page in result:
    print(f"\n--- Page {page['page']} ---")
    print(page["text"])


# Basic validation
assert len(result) == 2
assert result[0]["page"] == 1
assert "Artificial Intelligence" in result[0]["text"]
assert "Retrieval Augmented Generation" in result[1]["text"]

print("\nAll tests passed!")
