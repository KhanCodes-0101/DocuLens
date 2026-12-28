
import math
import time
from pypdf import PdfReader


# --------------------------------------------------
# 1. EXTRACT TEXT FROM PDF
# --------------------------------------------------

def extract_text(pdf_file):
    pdf_file.seek(0)
    reader = PdfReader(pdf_file)

    pages = []

    for page in reader.pages:
        page_text = page.extract_text() or ""
        pages.append(page_text)

    return "\n\n".join(pages)


# --------------------------------------------------
# 2. SPLIT TEXT INTO CHUNKS
# --------------------------------------------------

def split_text(text, chunk_size=6000, overlap=400):

    if chunk_size <= overlap:
        raise ValueError("Chunk size must be greater than overlap.")

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks


# --------------------------------------------------
# 3. GENERATE BATCH EMBEDDINGS
# --------------------------------------------------

def get_embeddings(client, texts, batch_size=8, max_retries=3):

    all_embeddings = []

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        for attempt in range(max_retries):

            try:

                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch
                )

                if not response.embeddings:
                    raise ValueError("Gemini returned empty embeddings.")

                if len(response.embeddings) != len(batch):
                    raise ValueError("Embedding count does not match batch size.")

                for item in response.embeddings:
                    all_embeddings.append(item.values)

                break

            except Exception as e:

                is_rate_limit = (
                    getattr(e, "code", None) == 429
                    or "429" in str(e)
                    or "RESOURCE_EXHAUSTED" in str(e)
                )

                if not is_rate_limit or attempt == max_retries - 1:
                    raise

                wait_time = 60 * (attempt + 1)

                print(
                    f"Embedding quota reached. "
                    f"Retrying in {wait_time} seconds."
                )

                time.sleep(wait_time)

    return all_embeddings


# Single-text embedding for questions

def get_embedding(client, text):

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )

    return response.embeddings[0].values


# --------------------------------------------------
# 4. COSINE SIMILARITY
# --------------------------------------------------

def cosine_similarity(vec1, vec2):

    if len(vec1) != len(vec2):
        return 0

    dot_product = sum(
        a * b for a, b in zip(vec1, vec2)
    )

    magnitude1 = math.sqrt(
        sum(a * a for a in vec1)
    )

    magnitude2 = math.sqrt(
        sum(b * b for b in vec2)
    )

    if magnitude1 == 0 or magnitude2 == 0:
        return 0

    return dot_product / (magnitude1 * magnitude2)


# --------------------------------------------------
# 5. RETRIEVE RELEVANT CHUNKS
# --------------------------------------------------

def retrieve_relevant_chunks(
    client,
    question,
    chunks,
    embeddings,
    top_k=4
):

    question_embedding = get_embedding(client, question)

    scores = []

    for i, embedding in enumerate(embeddings):

        score = cosine_similarity(
            question_embedding,
            embedding
        )

        scores.append((score, i))

    scores.sort(reverse=True)

    relevant_chunks = [
        chunks[i]
        for score, i in scores[:top_k]
    ]

    return relevant_chunks


# --------------------------------------------------
# 6. EXTRACT PAGE-WISE CHUNKS
# --------------------------------------------------

def extract_page_chunks(pdf_file, chunk_size=6000, overlap=400):

    pdf_file.seek(0)
    reader = PdfReader(pdf_file)

    page_chunks = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text() or ""

        start = 0

        while start < len(page_text):

            end = min(start + chunk_size, len(page_text))

            chunk = page_text[start:end].strip()

            if chunk:
                page_chunks.append({
                    "text": chunk,
                    "page": page_number
                })

            if end == len(page_text):
                break

            start = end - overlap

    return page_chunks

def retrieve_relevant_page_chunks(client, question, page_chunks, embeddings, top_k=4):

    question_embedding = get_embedding(client, question)

    scores = []

    for i, embedding in enumerate(embeddings):
        score = cosine_similarity(question_embedding, embedding)
        scores.append((score, i))

    scores.sort(reverse=True)

    relevant_chunks = [
        page_chunks[i] for score, i in scores[:top_k]
    ]

    return relevant_chunks
