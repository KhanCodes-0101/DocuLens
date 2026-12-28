import os, json, hashlib, html
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pdf_reader import extract_page_chunks, get_embeddings, retrieve_relevant_page_chunks
MODEL = "gemini-3.5-flash-lite"

# ---------- Setup ----------
st.set_page_config(page_title="DocuLens | AI PDF Workspace", page_icon="📚", layout="wide")
load_dotenv()

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except (KeyError, FileNotFoundError):
    api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("GEMINI_API_KEY is missing. Check Streamlit Secrets or your .env file.")
    st.stop()

client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=120000,
        retry_options=types.HttpRetryOptions(
            attempts=4, initial_delay=2.0, max_delay=20.0,
            http_status_codes=[429, 500, 502, 503, 504]
        )
    )
)

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

/* Animated aurora background */
.stApp {
    position: relative;
    isolation: isolate;
    background: linear-gradient(135deg, #080d1b 0%, #10162b 48%, #0a1b2b 100%);
    background-attachment: fixed;
    color: #eef2ff;
    font-family: 'DM Sans', sans-serif;
}
.stApp::before {
    content: "";
    position: fixed;
    inset: -22%;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(ellipse at 18% 24%, rgba(124, 58, 237, .30), transparent 32%),
        radial-gradient(ellipse at 82% 22%, rgba(6, 182, 212, .22), transparent 30%),
        radial-gradient(ellipse at 58% 82%, rgba(79, 70, 229, .22), transparent 34%),
        radial-gradient(ellipse at 8% 88%, rgba(14, 165, 164, .13), transparent 28%);
    filter: blur(38px);
    animation: auroraDrift 22s ease-in-out infinite alternate;
}
.stApp::after {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    background-image: radial-gradient(rgba(203, 213, 225, .22) .75px, transparent .75px);
    background-size: 30px 30px;
    opacity: .16;
    mask-image: linear-gradient(to bottom, black, transparent 92%);
}
@keyframes auroraDrift {
    0%   { transform: translate3d(-2%, -1%, 0) scale(1); }
    50%  { transform: translate3d(2%, 1.5%, 0) scale(1.06); }
    100% { transform: translate3d(-1%, 2%, 0) scale(1.02); }
}

/* Keep app content above the animated background */
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stSidebar"] {
    position: relative;
    z-index: 1;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMain"] { background: transparent; }
[data-testid="stSidebar"] {
    background: rgba(13, 20, 39, .86);
    border-right: 1px solid rgba(148, 163, 184, .16);
    backdrop-filter: blur(18px);
}
.main .block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
h1, h2, h3 { color: #f8fafc; }

/* Glass-style hero and feature cards */
.hero {
    position: relative;
    overflow: hidden;
    padding: 30px;
    border: 1px solid rgba(196, 181, 253, .28);
    border-radius: 22px;
    background: linear-gradient(115deg, rgba(49, 35, 91, .82), rgba(24, 49, 79, .78), rgba(13, 68, 78, .70));
    box-shadow: 0 18px 55px rgba(4, 8, 20, .22), inset 0 1px 0 rgba(255,255,255,.10);
    backdrop-filter: blur(16px);
    margin-bottom: 22px;
}
.hero::after {
    content: "";
    position: absolute;
    width: 240px;
    height: 240px;
    right: -85px;
    top: -135px;
    border-radius: 50%;
    background: rgba(103, 232, 249, .16);
    filter: blur(12px);
    pointer-events: none;
}
.hero p { color: #d4dbea; }
.tag { font-size: 11px; font-weight: 800; letter-spacing: 2px; color: #c4b5fd; }
.card {
    background: linear-gradient(145deg, rgba(29, 41, 68, .82), rgba(16, 27, 48, .78));
    border: 1px solid rgba(148, 163, 184, .20);
    border-radius: 17px;
    padding: 20px;
    min-height: 125px;
    margin-bottom: 12px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, .12);
    backdrop-filter: blur(14px);
    transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
}
.card:hover {
    transform: translateY(-5px);
    border-color: rgba(167, 139, 250, .65);
    box-shadow: 0 16px 38px rgba(76, 29, 149, .20);
}
.card p { color: #b8c4d9; font-size: 13px; }

/* Interactive controls */
.stButton > button {
    border: 1px solid rgba(196, 181, 253, .20);
    border-radius: 11px;
    background: linear-gradient(105deg, #7c3aed, #4f46e5 58%, #0891b2);
    color: white;
    font-weight: 700;
    transition: transform .2s ease, box-shadow .2s ease, filter .2s ease;
    box-shadow: 0 5px 18px rgba(79, 70, 229, .18);
}
.stButton > button:hover {
    transform: translateY(-2px);
    filter: brightness(1.10);
    border-color: rgba(196, 181, 253, .55);
    box-shadow: 0 9px 25px rgba(79, 70, 229, .30);
    color: white;
}
.stDownloadButton > button {
    border-radius: 10px;
    background: rgba(20, 48, 69, .85);
    color: #a5f3fc;
    border: 1px solid rgba(103, 232, 249, .30);
}
[data-testid="stMetric"] {
    background: rgba(21, 31, 53, .72);
    border: 1px solid rgba(148, 163, 184, .18);
    border-radius: 14px;
    padding: 12px;
    backdrop-filter: blur(12px);
}
[data-testid="stFileUploader"] {
    background: rgba(21, 31, 53, .62);
    border: 1px dashed rgba(167, 139, 250, .65);
    border-radius: 14px;
    padding: 10px;
}
.stTextInput input, .stTextArea textarea {
    background: rgba(21, 31, 53, .88);
    color: white;
    border: 1px solid #465575;
    border-radius: 10px;
}
.stProgress > div > div > div { background: linear-gradient(90deg, #a78bfa, #22d3ee); }

/* Respect users who prefer reduced motion */
@media (prefers-reduced-motion: reduce) {
    .stApp::before { animation: none; }
    .card, .stButton > button { transition: none; }
}
</style>
""", unsafe_allow_html=True)


# ---------- Helpers ----------
def ask_ai(prompt, json_mode=False):
    config = types.GenerateContentConfig(response_mime_type="application/json") if json_mode else None
    result = client.models.generate_content(model=MODEL, contents=prompt, config=config)
    if not result.text:
        raise ValueError("Gemini returned an empty response.")
    return result.text


def show_ai_error(task, error):
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    details = str(error)
    if code == 503 or "503" in details:
        st.warning(f"{task}: Gemini is temporarily busy. Wait a little and click the button again. Your PDF is safe.")
    elif code == 429 or "429" in details:
        st.warning(f"{task}: Gemini's request limit was reached. Wait briefly before trying again.")
    else:
        st.error(f"{task}: {details[:350]}")


def get_summary():
    if "summary" not in st.session_state:
        st.session_state.summary = ask_ai(f"""Create a clear, detailed study summary of this PDF.
Include its purpose, main sections, important concepts, definitions, facts, formulas and conclusions.
Use headings and bullet points. Explain simply. Do not invent information.

PDF:\n{text[:60000]}""")
    return st.session_state.summary


def navigate(destination):
    st.session_state.page = destination


def open_summary():
    st.session_state.page = PAGES[1]
    st.session_state.run_summary = True


def load_json_cache():
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def save_json_cache(data):
    temp = CACHE_FILE + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(temp, CACHE_FILE)

# ---------- Sidebar ----------
PAGES = ["🏠 Dashboard", "📖 PDF Studio", "🧠 Study Lab", "💬 AI Chat"]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]

with st.sidebar:
    st.markdown("## 📚 <span style='color:#a78bfa'>DocuLens</span>", unsafe_allow_html=True)
    st.caption("YOUR AI DOCUMENT WORKSPACE")
    st.divider()
    page = st.radio("WORKSPACE", PAGES, key="page")
    st.divider()
    uploaded = st.file_uploader("Upload a PDF", type="pdf", key="pdf_upload")
    st.caption("Powered by Gemini AI")

if uploaded is None:
    st.markdown("""
    <div class="hero"><div class="tag">WELCOME TO DOCULENS</div>
    <h1>Read less. <span style="color:#67e8f9">Understand more.</span></h1>
    <p>Turn your PDFs into summaries, answers, quizzes and flashcards.</p>
    <h3>✨ Your personal AI learning workspace</h3></div>
    """, unsafe_allow_html=True)
    st.subheader("Explore your workspace")
    a, b = st.columns(2)
    features = [("📖 PDF Studio", "Summaries, section breakdowns and key concepts."),
                ("💬 AI Chat", "Ask questions and get PDF page references."),
                ("🧠 Study Lab", "Test yourself with quizzes and flashcards."),
                ("⚡ Smart learning", "Turn document content into useful study material.")]
    for i, (name, desc) in enumerate(features):
        with (a if i % 2 == 0 else b):
            st.markdown(f"<div class='card'><h3>{name}</h3><p>{desc}</p></div>", unsafe_allow_html=True)
    st.info("Upload a PDF from the sidebar to get started.")
    st.stop()

# ---------- Read PDF once per uploaded file ----------
file_bytes = uploaded.getvalue()
file_id = hashlib.sha256(file_bytes).hexdigest()
if st.session_state.get("file_id") != file_id:
    try:
        pages = extract_page_chunks(BytesIO(file_bytes), chunk_size=6000, overlap=400)
        extracted_text = "\n\n".join(item["text"] for item in pages)
        if not extracted_text.strip():
            st.error("No readable text was found in this PDF.")
            st.stop()
        st.session_state.file_id = file_id
        st.session_state.pages = pages
        st.session_state.text = extracted_text
        for key in ["summary", "section_summary", "key_points", "important_questions", "quiz", "quiz_index", "quiz_answers", "quiz_checked", "quiz_done", "flashcards", "flash_index", "flash_revealed", "learned", "chat_history", "embeddings", "indexed_file_id", "quiz_version"]:
            st.session_state.pop(key, None)
    except Exception as exc:
        st.error("Could not read this PDF.")
        st.exception(exc)
        st.stop()

pages = st.session_state.pages
text = st.session_state.text
chunks = [item["text"] for item in pages]
page_cache_id = file_id + "_pages_v1"

# ---------- Header ----------
st.markdown(f"<div class='hero'><div class='tag'>YOUR AI WORKSPACE</div><h1>{uploaded.name}</h1><p>Your document is ready. Choose what you want to do next.</p></div>", unsafe_allow_html=True)
metrics = st.columns(3)
metrics[0].metric("PDF pages", len(set(p["page"] for p in pages)))
metrics[1].metric("Text chunks", len(chunks))
metrics[2].metric("Characters", f"{len(text):,}")

# ---------- Dashboard ----------
if page == PAGES[0]:
    st.subheader("What would you like to do?")
    left, right = st.columns(2)
    choices = [("📖 PDF Studio", "Summarize and explore your document."),
               ("🧠 Study Lab", "Create quizzes and flashcards."),
               ("💬 AI Chat", "Ask your PDF anything."),
               ("✨ Quick summary", "Generate a complete document summary.")]
    for i, (title, desc) in enumerate(choices):
        with (left if i % 2 == 0 else right):
            st.markdown(f"<div class='card'><h3>{title}</h3><p>{desc}</p></div>", unsafe_allow_html=True)
            if title == "✨ Quick summary":
                st.button("Generate summary", key="dash_summary", use_container_width=True, on_click=open_summary)
            else:
                if st.button("Open", key=f"go_{i}", use_container_width=True, on_click=navigate, args=(title,)):
                    pass

# ---------- PDF Studio ----------
elif page == PAGES[1]:
    st.subheader("📖 PDF Studio")
    t1, t2, t3 = st.tabs(["✨ Summary", "📚 Sections", "💡 Key points"])
    with t1:
        st.write("Get the main ideas and important details in one organized summary.")
        run_summary = st.session_state.pop("run_summary", False)
        if st.button("Generate complete summary", key="make_summary") or run_summary:
            with st.spinner("Reading and summarizing your PDF..."):
                try:
                    get_summary()
                except Exception as exc:
                    show_ai_error("Summary generation failed", exc)
        if "summary" in st.session_state:
            st.markdown(st.session_state.summary)
            st.download_button("⬇️ Download summary", st.session_state.summary, "DocuLens_Summary.txt", "text/plain")
    with t2:
        st.write("Break the PDF into its main chapters or logical sections.")
        if st.button("Generate section summary", key="make_sections"):
            with st.spinner("Finding the document structure..."):
                try:
                    st.session_state.section_summary = ask_ai(f"Identify the actual chapters or major sections in this PDF. For each, give its title, main idea and key points. Do not invent headings or content. If there are no chapters, group the content into logical sections.\n\nPDF:\n{text[:50000]}")
                except Exception as exc:
                    show_ai_error("Section analysis failed", exc)
        if "section_summary" in st.session_state:
            st.markdown(st.session_state.section_summary)
    with t3:
        st.write("Extract definitions, facts, formulas and concepts worth remembering.")
        if st.button("Extract key points", key="make_points"):
            with st.spinner("Extracting important concepts..."):
                try:
                    st.session_state.key_points = ask_ai(f"Extract important points, definitions, facts, formulas and concepts to remember from this PDF summary. Use headings and concise bullets. Do not invent information.\n\nSUMMARY:\n{get_summary()}")
                except Exception as exc:
                    show_ai_error("Key point extraction failed", exc)
        if "key_points" in st.session_state:
            st.markdown(st.session_state.key_points)

# ---------- Study Lab ----------
elif page == PAGES[2]:
    st.subheader("🧠 Study Lab")
    qtab, quiztab, flashtab = st.tabs(["📝 Questions", "🎯 Quiz", "🃏 Flashcards"])
    with qtab:
        st.write("Generate a focused revision set from your PDF.")
        if st.button("Generate 15 important questions", key="make_questions"):
            with st.spinner("Creating your question set..."):
                try:
                    st.session_state.important_questions = ask_ai(f"Create exactly 15 non-repeating questions from this PDF summary: 5 short-answer, 5 descriptive and 5 exam/interview questions. Use only the PDF.\n\n{get_summary()}")
                except Exception as exc:
                    show_ai_error("Question generation failed", exc)
        if "important_questions" in st.session_state:
            st.markdown(st.session_state.important_questions)

    with quiztab:
        if st.button("✨ Generate a new 10-question quiz", key="make_quiz"):
            with st.spinner("Building your quiz..."):
                try:
                    raw = ask_ai(f"Create exactly 10 multiple-choice questions using only this PDF summary. Return JSON: {{\"questions\":[{{\"question\":\"...\",\"options\":{{\"A\":\"...\",\"B\":\"...\",\"C\":\"...\",\"D\":\"...\"}},\"answer\":\"A\",\"explanation\":\"...\"}}]}}. Every question must have four options and one correct answer.\n\n{get_summary()}", json_mode=True)
                    data = json.loads(raw)
                    qs = data.get("questions", [])
                    if len(qs) != 10 or any(
                        set(q.get("options", {})) != {"A", "B", "C", "D"}
                        or q.get("answer") not in {"A", "B", "C", "D"}
                        or not q.get("question")
                        or not q.get("explanation")
                        for q in qs
                    ):
                        raise ValueError("Gemini returned an invalid quiz. Generate it again.")
                    st.session_state.quiz = qs
                    st.session_state.quiz_version = st.session_state.get("quiz_version", 0) + 1
                    st.session_state.quiz_index = 0
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_checked = False
                    st.session_state.quiz_done = False
                except Exception as exc:
                    show_ai_error("Quiz generation failed", exc)

        if "quiz" in st.session_state:
            qs = st.session_state.quiz
            idx = st.session_state.get("quiz_index", 0)
            answers = st.session_state.quiz_answers
            if st.session_state.get("quiz_done"):
                score = sum(answers.get(i) == q["answer"] for i, q in enumerate(qs))
                st.markdown("### 🏆 Quiz complete!")
                st.metric("Your score", f"{score}/10")
                st.progress(score / 10)
                st.write("🌟 Excellent work!" if score >= 8 else "👏 Good effort. Review the explanations." if score >= 5 else "📚 Keep practising. You can do it!")
                with st.expander("Review all answers"):
                    for n, q in enumerate(qs):
                        st.markdown(f"**{n+1}. {q['question']}**")
                        st.write(f"Your answer: {answers.get(n, 'Not answered')} · Correct: {q['answer']}. {q['options'][q['answer']]}")
                        st.caption(q["explanation"])
                if st.button("Try another quiz", key="retry_quiz"):
                    for key in ["quiz", "quiz_index", "quiz_answers", "quiz_checked", "quiz_done"]:
                        st.session_state.pop(key, None)
                    st.rerun()
            else:
                q = qs[idx]
                st.progress((idx + 1) / len(qs))
                st.caption(f"QUESTION {idx + 1} OF {len(qs)}")
                st.markdown(f"### {q['question']}")
                with st.form(f"question_{file_id}_{idx}"):
                    selected = st.radio("Choose one answer", list("ABCD"), format_func=lambda x: f"{x}. {q['options'][x]}", index=None, key=f"answer_{file_id}_{st.session_state.quiz_version}_{idx}")
                    checked = st.form_submit_button("Check answer")
                if checked:
                    if selected is None:
                        st.warning("Choose an answer first.")
                    else:
                        answers[idx] = selected
                        st.session_state.quiz_checked = True
                        st.rerun()
                if st.session_state.get("quiz_checked"):
                    correct = answers.get(idx) == q["answer"]
                    st.success("Correct! 🎉" if correct else f"Not quite. Correct answer: {q['answer']}. {q['options'][q['answer']]}")
                    st.info(q["explanation"])
                    if idx > 0 and st.button("← Previous", key="quiz_prev"):
                        st.session_state.quiz_index -= 1
                        st.session_state.quiz_checked = True
                        st.rerun()
                    label = "Finish quiz" if idx == len(qs) - 1 else "Next question →"
                    if st.button(label, key="quiz_next"):
                        if idx == len(qs) - 1:
                            st.session_state.quiz_done = True
                        else:
                            st.session_state.quiz_index += 1
                        st.session_state.quiz_checked = False
                        st.rerun()

    with flashtab:
        if st.button("🃏 Generate flashcards", key="make_flashcards"):
            with st.spinner("Creating your flashcards..."):
                try:
                    raw = ask_ai(f"Create 8 useful flashcards from this PDF summary. Return JSON with a cards array; each card has front (a question or concept) and back (a concise answer). Use only the PDF.\n\n{get_summary()}", json_mode=True)
                    cards = json.loads(raw).get("cards", [])
                    if len(cards) < 4 or any(not c.get("front") or not c.get("back") for c in cards):
                        raise ValueError("Flashcards were not returned in the expected format. Try again.")
                    st.session_state.flashcards = cards
                    st.session_state.flash_index = 0
                    st.session_state.flash_revealed = False
                    st.session_state.learned = []
                except Exception as exc:
                    show_ai_error("Flashcard generation failed", exc)
        if "flashcards" in st.session_state:
            cards = st.session_state.flashcards
            idx = st.session_state.flash_index
            st.progress((idx + 1) / len(cards))
            st.caption(f"CARD {idx + 1} OF {len(cards)} · {len(st.session_state.learned)} MARKED LEARNED")
            card_text = html.escape(str(cards[idx]['back'] if st.session_state.flash_revealed else cards[idx]['front']))
            card_label = "ANSWER" if st.session_state.flash_revealed else "QUESTION"
            st.markdown(f"<div class='card' style='min-height:190px;text-align:center;display:flex;flex-direction:column;justify-content:center'><div class='tag'>{card_label}</div><h2>{card_text}</h2><p>Tap reveal to flip this card.</p></div>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            if c1.button("← Previous", disabled=idx == 0, key="flash_prev"):
                st.session_state.flash_index -= 1
                st.session_state.flash_revealed = False
                st.rerun()
            if c2.button("↻ Reveal / hide", key="flash_flip"):
                st.session_state.flash_revealed = not st.session_state.flash_revealed
                st.rerun()
            if c3.button("Next →", disabled=idx == len(cards) - 1, key="flash_next"):
                st.session_state.flash_index += 1
                st.session_state.flash_revealed = False
                st.rerun()
            if st.session_state.flash_revealed and idx not in st.session_state.learned:
                if st.button("✓ Mark as learned", key="mark_learned"):
                    st.session_state.learned.append(idx)
                    st.rerun()

# ---------- AI Chat ----------
elif page == PAGES[3]:
    st.subheader("💬 Chat with your PDF")
    st.caption("Ask questions, explore ideas and get answers linked to PDF pages.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    for item in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            st.markdown(item["answer"])
            st.caption("PDF pages: " + ", ".join(map(str, item["pages"])))
    prompts = st.columns(3)
    examples = ["Summarize this PDF", "What are the key concepts?", "Create revision notes"]
    for col, prompt in zip(prompts, examples):
        if col.button(prompt, use_container_width=True):
            st.session_state.pending_question = prompt
            st.rerun()
    question = st.chat_input("Ask something about your PDF...")
    question = question or st.session_state.pop("pending_question", None)
    if question:
        try:
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                if st.session_state.get("indexed_file_id") != page_cache_id:
                    with st.spinner("Preparing your PDF search index..."):
                        cache = load_json_cache()
                        embeddings = cache.get(page_cache_id)
                        if not embeddings or len(embeddings) != len(chunks):
                            embeddings = get_embeddings(client, chunks, batch_size=4)
                            cache[page_cache_id] = embeddings
                            save_json_cache(cache)
                        st.session_state.embeddings = embeddings
                        st.session_state.indexed_file_id = page_cache_id
                with st.spinner("Searching your PDF..."):
                    found = retrieve_relevant_page_chunks(client, question, pages, st.session_state.embeddings, top_k=4)
                    context = "\n\n".join(f"[PDF Page {x['page']}]\n{x['text']}" for x in found)
                    source_pages = sorted({x["page"] for x in found})
                    history = "\n".join(f"User: {x['question']}\nAssistant: {x['answer']}" for x in st.session_state.chat_history[-4:])
                    answer = ask_ai(f"Answer using only the retrieved PDF content. If not available, say so. Cite only page numbers shown in the context.\n\nRECENT CHAT:\n{history}\n\nPDF CONTENT:\n{context}\n\nQUESTION:\n{question}")
                st.markdown(answer)
                st.caption("PDF pages: " + ", ".join(map(str, source_pages)))
            st.session_state.chat_history.append({"question": question, "answer": answer, "pages": source_pages})
        except Exception as exc:
            show_ai_error("Could not answer that question", exc)
    if st.session_state.chat_history and st.button("🗑️ Clear chat", key="clear_chat"):
        st.session_state.chat_history = []
        st.rerun()
