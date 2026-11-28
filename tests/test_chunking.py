from app.chunking import chunk_text

# Sample input
pages = [{"page": 1, "text": "A" * 1200}, {"page": 2, "text": "B" * 300}]


# Run chunking
chunks = chunk_text(pages, chunk_size=500, overlap=100)


# Print results
for chunk in chunks:

    print(f"\nChunk ID: {chunk['chunk_id']}")
    print(f"Page: {chunk['page']}")
    print(f"Length: {len(chunk['text'])}")
    print(f"Preview: {chunk['text'][:50]}")


# Validate
assert len(chunks) == 4

assert chunks[0]["page"] == 1
assert chunks[1]["page"] == 1
assert chunks[2]["page"] == 1
assert chunks[3]["page"] == 2

assert len(chunks[0]["text"]) == 500
assert len(chunks[1]["text"]) == 500
assert len(chunks[2]["text"]) == 400
assert len(chunks[3]["text"]) == 300

assert chunks[0]["text"][-100:] == chunks[1]["text"][:100]

print("\nAll chunking tests passed!")
