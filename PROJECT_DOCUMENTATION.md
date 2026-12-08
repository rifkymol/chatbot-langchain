# Dokumentasi Teknis AI Chatbot API

Dokumen ini menjelaskan requirement, struktur, logic aplikasi, dan metode RAG yang dipakai di project `ai-chatbot-api`.

Project ini adalah aplikasi chatbot berbasis dokumen. Backend dibuat dengan FastAPI, data knowledge disimpan sebagai vector di PostgreSQL + pgvector, lalu jawaban dibuat dengan OpenAI melalui LangChain dan LangGraph. Project juga punya frontend Next.js untuk UI chat, upload knowledge, memilih source, dan menghapus knowledge.

## 1. System Requirement

### Backend

Requirement utama backend:

- Python 3.13+
- FastAPI
- Uvicorn
- PostgreSQL
- pgvector
- Docker Desktop
- OpenAI API key dengan quota aktif

Dependency Python ada di `requirements.txt`:

```txt
fastapi[standard]
uvicorn
python-dotenv

sqlalchemy
psycopg[binary]
alembic

langchain
langchain-openai
langchain-postgres
langgraph
langchain-text-splitters

pypdf
python-multipart
langchain-community

pymupdf
pillow
```

Fungsi penting dependency:

- `fastapi`: membuat REST API.
- `uvicorn`: menjalankan server FastAPI.
- `sqlalchemy`: ORM untuk koneksi database dan table chat history.
- `psycopg`: driver PostgreSQL.
- `langchain-openai`: koneksi ke OpenAI chat model, embedding model, dan vision model.
- `langchain-postgres`: integrasi LangChain dengan PostgreSQL pgvector.
- `langgraph`: membuat alur chatbot berbentuk graph.
- `langchain-text-splitters`: memotong dokumen panjang menjadi chunk.
- `pypdf`, `pymupdf`, `pillow`: membaca PDF dan image.
- `python-multipart`: menerima upload file di FastAPI.

### Frontend

Frontend ada di folder `frontend/`.

Requirement frontend:

- Node.js 20+
- npm
- Next.js 16
- React 19
- TypeScript
- Tailwind CSS

Dependency frontend utama dari `frontend/package.json`:

```json
{
  "dependencies": {
    "lucide-react": "^1.17.0",
    "next": "16.2.7",
    "react": "19.2.4",
    "react-dom": "19.2.4"
  }
}
```

### Database

Database dijalankan dengan Docker Compose:

```yaml
services:
  postgres:
    image: pgvector/pgvector:pg16
    container_name: ai_chatbot_postgres
    ports:
      - "5432:5432"
    environment:
      POSTGRES_USER: chatbot_user
      POSTGRES_PASSWORD: chatbot_password
      POSTGRES_DB: chatbot_db
```

Project memakai image `pgvector/pgvector:pg16`, jadi PostgreSQL sudah punya extension pgvector untuk menyimpan embedding.

### Environment Variable

Contoh konfigurasi ada di `.env.example`:

```env
OPENAI_API_KEY=your_openai_api_key
DATABASE_URL=postgresql+psycopg://chatbot_user:chatbot_password@localhost:5432/chatbot_db
COLLECTION_NAME=knowledge_base
```

Config dibaca dari `app/config.py`:

```python
load_dotenv(override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-nano")
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", OPENAI_CHAT_MODEL)
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

DATABASE_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "knowledge_base")
```

Variable penting:

- `OPENAI_API_KEY`: API key untuk OpenAI.
- `OPENAI_BASE_URL`: base URL OpenAI API.
- `OPENAI_CHAT_MODEL`: model untuk generate jawaban.
- `OPENAI_VISION_MODEL`: model untuk analisis gambar/PDF visual.
- `OPENAI_EMBEDDING_MODEL`: model untuk membuat embedding.
- `DATABASE_URL`: koneksi PostgreSQL.
- `COLLECTION_NAME`: nama collection di PGVector.
- `CORS_ORIGINS`: daftar origin frontend yang boleh akses backend.

## 2. Struktur Project

```text
.
├── app/
│   ├── main.py
│   ├── config.py
│   ├── database.py
│   ├── models.py
│   ├── schemas.py
│   ├── routers/
│   │   ├── chat.py
│   │   └── knowledge.py
│   └── services/
│       ├── chat_service.py
│       ├── graph_service.py
│       ├── vector_service.py
│       └── vision_service.py
├── frontend/
├── tests/
├── docker-compose.yml
├── requirements.txt
├── README.md
└── PROJECT_DOCUMENTATION.md
```

Penjelasan folder utama:

- `app/main.py`: entrypoint FastAPI.
- `app/routers/`: daftar endpoint API.
- `app/services/`: logic utama aplikasi.
- `app/schemas.py`: validasi request dan response.
- `app/models.py`: model database SQLAlchemy.
- `frontend/`: UI chatbot.
- `tests/`: unit/API test.

## 3. Entry Point Aplikasi

File `app/main.py` membuat aplikasi FastAPI, mengaktifkan CORS, membuat table database, dan memasang router.

```python
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="AI Chatbot API",
    description="FastAPI + LangChain + LangGraph + PostgreSQL + pgvector",
    version="1.0.0"
)

app.include_router(chat.router)
app.include_router(knowledge.router)
```

Logic penting:

- `Base.metadata.create_all(bind=engine)` membuat table database dari model SQLAlchemy jika belum ada.
- `app.include_router(chat.router)` mengaktifkan endpoint `/chat`.
- `app.include_router(knowledge.router)` mengaktifkan endpoint `/knowledge`.
- CORS dipakai supaya frontend lokal seperti `localhost:3000` bisa memanggil backend.

Health check:

```python
@app.get("/")
def root():
    return {
        "message": "AI Chatbot API is running"
    }
```

## 4. Database dan Chat History

Database diatur di `app/database.py`:

```python
engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()
```

Dependency untuk endpoint:

```python
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

Model chat history ada di `app/models.py`:

```python
class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, index=True)
    role = Column(String)
    content = Column(Text)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
```

Table `chat_messages` menyimpan:

- `session_id`: ID percakapan.
- `role`: `user` atau `assistant`.
- `content`: isi pesan.
- `created_at`: waktu pesan dibuat.

## 5. Schema Request dan Response

Schema ada di `app/schemas.py`.

```python
class ChatRequest(BaseModel):
    session_id: str
    message: str
    source: Optional[str | List[str]] = None
    mode: Optional[str] = "auto"
```

`ChatRequest` dipakai untuk request `/chat`.

Contoh request:

```json
{
  "session_id": "user_001",
  "message": "Apa isi dokumen ini?",
  "source": ["manual.pdf", "faq.pdf"],
  "mode": "auto"
}
```

Response chat:

```python
class ChatResponse(BaseModel):
    answer: str
    intent: Optional[str] = None
    sources: List[SourceItem] = []
```

Response tidak hanya berisi jawaban, tapi juga:

- `intent`: jenis pertanyaan yang terdeteksi.
- `sources`: chunk/source dokumen yang dipakai untuk menjawab.

Knowledge text:

```python
class KnowledgeRequest(BaseModel):
    title: str
    content: str
```

## 6. Endpoint Chat

Endpoint chat ada di `app/routers/chat.py`.

```python
@router.post("", response_model=ChatResponse)
def chat(payload: ChatRequest, db: Session = Depends(get_db)):
```

Alur endpoint `/chat`:

1. Simpan pesan user ke database.
2. Ambil beberapa pesan terakhir dari session yang sama.
3. Ubah history menjadi teks.
4. Jalankan LangGraph RAG.
5. Simpan jawaban assistant.
6. Return `ChatResponse`.

Potongan kode utama:

```python
save_message(
    db=db,
    session_id=payload.session_id,
    role="user",
    content=payload.message
)

history_message = get_chat_history(
    db=db,
    session_id=payload.session_id,
    limit=6
)

history_text = "\n".join([
    f"{message.role}: {message.content}"
    for message in reversed(history_message)
])
```

Bagian ini menyimpan pesan user, lalu mengambil 6 pesan terakhir sebagai context percakapan.

Graph dipanggil di sini:

```python
result = run_chatbot_graph(
    question=payload.message,
    chat_history=history_text,
    source=payload.source,
    mode=payload.mode
)
answer = result["answer"]
```

Error handling:

```python
except RateLimitError as exc:
    raise HTTPException(
        status_code=503,
        detail="OpenAI quota or rate limit error. Check your API billing/quota.",
    ) from exc
```

Jika OpenAI API key tidak punya quota, API akan return `503` dengan pesan yang jelas.

## 7. Endpoint Knowledge

Endpoint knowledge ada di `app/routers/knowledge.py`.

### Add Text Knowledge

```python
@router.post("")
def add_knowledge(payload: KnowledgeRequest):
    return add_text_to_vector_store(
        title=payload.title,
        content=payload.content
    )
```

Dipakai untuk memasukkan knowledge manual berupa `title` dan `content`.

### Upload PDF

```python
@router.post("/upload-pdf")
async def upload_pdf(
    file: UploadFile = File(...),
    analyze_images: bool = Query(True),
    max_images: int | None = Query(10),
    fallback_render_pages: bool = Query(True),
    max_render_pages: int = Query(8),
):
```

PDF diproses sebagai:

- teks PDF,
- embedded image di dalam PDF,
- rendered page fallback untuk halaman yang kemungkinan visual.

### Upload Image

```python
@router.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    return await add_image_to_vector_store(file=file)
```

Image yang didukung:

- JPG
- PNG
- WEBP

Image dianalisis dengan vision model, lalu hasil analisisnya disimpan sebagai knowledge.

### Debug Search

```python
@router.get("/debug-search")
def debug_search(query: str = Query(...), k: int = Query(5)):
```

Dipakai untuk melihat hasil pencarian vector database.

### List Sources

```python
@router.get("/sources")
def get_knowledge_sources():
    return list_knowledge_sources()
```

Dipakai untuk melihat daftar source knowledge yang sudah tersimpan.

### Summary

```python
@router.get("/summary")
def summarize_knowledge_source(source: str = Query(...), limit: int = Query(20)):
```

Dipakai untuk membuat ringkasan bebas dari satu source.

```python
@router.get("/structured-summary")
def structured_summary_knowledge_source(source: str = Query(...), limit: int = Query(20)):
```

Dipakai untuk membuat ringkasan terstruktur dalam bentuk JSON.

### Delete Source

```python
@router.delete("/source")
def delete_knowledge_source(source: str = Query(...)):
    return delete_knowledge_by_source(source)
```

Menghapus semua chunk knowledge berdasarkan `source` atau `title`.

## 8. Metode RAG yang Dipakai

RAG adalah singkatan dari Retrieval Augmented Generation.

Intinya:

```text
User bertanya
    ↓
Pertanyaan diubah menjadi embedding
    ↓
Cari chunk dokumen yang paling relevan di pgvector
    ↓
Gabungkan chunk menjadi context
    ↓
Kirim context + pertanyaan + chat history ke LLM
    ↓
LLM menjawab berdasarkan context
```

Project ini memakai RAG dengan komponen:

- `OpenAIEmbeddings` untuk membuat vector embedding.
- `PGVector` untuk menyimpan dan mencari vector.
- `RecursiveCharacterTextSplitter` untuk membagi dokumen menjadi chunk.
- `LangGraph` untuk mengatur alur retrieval dan generation.
- `ChatOpenAI` untuk menghasilkan jawaban akhir.

### 8.1 Ingestion

Ingestion adalah proses memasukkan knowledge ke vector database.

Untuk text knowledge:

```python
def add_text_to_vector_store(title: str, content: str):
    docs = split_documents([
        Document(
            page_content=content,
            metadata={
                "title": title,
                "source_type": "text"
            }
        )
    ])

    vector_store = get_vector_store()
    vector_store.add_documents(docs)
```

Penjelasan:

- Content dibuat menjadi `Document`.
- Metadata menyimpan `title` dan `source_type`.
- Dokumen dipotong menjadi chunk.
- Chunk disimpan ke PGVector.
- Saat disimpan, LangChain membuat embedding otomatis memakai `OpenAIEmbeddings`.

### 8.2 Chunking

Chunking dilakukan di `split_documents()`:

```python
def split_documents(documents: List[Document]):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    return splitter.split_documents(documents)
```

Makna config:

- `chunk_size=800`: setiap potongan teks sekitar 800 karakter.
- `chunk_overlap=100`: antar chunk overlap 100 karakter supaya konteks tidak terputus.

Kenapa perlu chunking:

- Dokumen panjang sulit dicari secara presisi.
- LLM tidak perlu menerima seluruh dokumen.
- Vector search lebih akurat jika unit pencarian kecil dan fokus.

### 8.3 Vector Store

PGVector dibuat di `get_vector_store()`:

```python
embeddings = OpenAIEmbeddings(
    model=OPENAI_EMBEDDING_MODEL,
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
)

def get_vector_store():
    return PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True,
        create_extension=True,
    )
```

Penjelasan:

- `OpenAIEmbeddings` mengubah text/query menjadi vector.
- `PGVector` menyimpan vector ke PostgreSQL.
- `collection_name` memisahkan knowledge dalam collection tertentu.
- `use_jsonb=True` membuat metadata disimpan sebagai JSONB.
- `create_extension=True` membantu membuat extension pgvector jika belum ada.

### 8.4 Retrieval

Retrieval dilakukan di `search_relevant_docs()`:

```python
def search_relevant_docs(
    query: str,
    k: int=8,
    min_score: float = 0.25,
    source: str | list[str] | None = None
):
    vector_store = get_vector_store()

    search_kwargs = build_search_kwargs(
        query=query,
        k=k,
        source=source,
    )

    results = vector_store.similarity_search_with_relevance_scores(
        **search_kwargs
    )
```

Project memakai similarity search dengan relevance score.

Filtering score:

```python
for doc, score in results:
    doc.metadata["relevance_score"] = score

    if score >= min_score:
        filtered_docs.append(doc)
```

Maknanya:

- Ambil kandidat chunk dari vector database.
- Simpan score ke metadata.
- Hanya chunk dengan score minimal `0.25` yang dipakai.

### 8.5 Source Filtering

User bisa membatasi pencarian ke file/source tertentu.

```python
def build_search_kwargs(
    query: str,
    k: int=8,
    source: str | list[str] | None = None
):
```

Jika ada source, filter dibuat seperti ini:

```python
search_kwargs["filter"] = {
    "$or": source_filters
}
```

Contoh:

```json
{
  "$or": [
    {"source": {"$eq": "manual.pdf"}},
    {"title": {"$eq": "manual.pdf"}}
  ]
}
```

Tujuannya supaya pertanyaan user hanya dijawab dari dokumen yang dipilih.

### 8.6 Context Building

Chunk hasil retrieval digabung menjadi context:

```python
def build_context_from_docs(docs):
    return "\n\n".join([
        f"Source: {doc.metadata.get('source') or doc.metadata.get('title')}\n"
        f"Source Type: {doc.metadata.get('source_type')}\n"
        f"Page: {doc.metadata.get('page')}\n"
        f"Image Index: {doc.metadata.get('image_index')}\n"
        f"Chunk Index: {doc.metadata.get('chunk_index')}\n"
        f"Content:\n{doc.page_content}"
        for doc in docs
    ])
```

Context berisi:

- nama source,
- tipe source,
- halaman,
- index gambar,
- index chunk,
- isi chunk.

Ini penting supaya model bisa menjawab dengan referensi yang jelas.

### 8.7 Generation

Generation dilakukan di `chat_service.py`:

```python
llm = ChatOpenAI(
    model=OPENAI_CHAT_MODEL,
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
    temperature=0.2,
)
```

Prompt dikirim dengan system message dan human message:

```python
messages = [
    SystemMessage(
        content=build_system_prompt(intent)
    ),
    HumanMessage(
        content=f"""
Chat History:
{chat_history}

Context Dokumen:
{context}

Intent:
{intent}

Pertanyaan User:
{question}
"""
    )
]

response = llm.invoke(messages)
```

Aturan penting di system prompt:

- Jawab hanya berdasarkan context dokumen.
- Jangan mengarang informasi di luar dokumen.
- Gunakan chat history hanya untuk memahami pertanyaan lanjutan.
- Jika informasi tidak ada di dokumen, bilang tidak ditemukan.
- Untuk customer service, jangan menjanjikan refund, booking, eskalasi, atau tindakan eksternal.

## 9. LangGraph Flow

Graph chatbot ada di `app/services/graph_service.py`.

State yang dibawa antar node:

```python
class ChatState(TypedDict):
    question: str
    context: str
    chat_history: str
    source: str | list[str] | None
    mode: str | None
    intent: str
    answer: str
    sources: List[Dict[str, Any]]
```

Graph dibangun seperti ini:

```python
def build_chat_graph():
    graph = StateGraph(ChatState)
    graph.add_node("detect_intent", detect_intent_node)
    graph.add_node("retrieve_context", retrieve_context_node)
    graph.add_node("generate_answer", generate_answer_node)

    graph.add_edge(START, "detect_intent")
    graph.add_edge("detect_intent", "retrieve_context")

    graph.add_conditional_edges(
        "retrieve_context",
        should_generate_answer,
        {
            "generate": "generate_answer",
            "end" : END,
        }
    )

    graph.add_edge("generate_answer", END)

    return graph.compile()
```

Flow graph:

```text
START
  ↓
detect_intent
  ↓
retrieve_context
  ↓
kalau context ada: generate_answer
kalau context kosong: END
  ↓
END
```

Kenapa pakai LangGraph:

- Alur chatbot lebih eksplisit.
- Mudah menambah node baru.
- Bisa membuat branching, misalnya stop jika context tidak ditemukan.
- State seperti `question`, `context`, `intent`, dan `sources` dibawa secara rapi.

## 10. Intent Detection

Project punya intent detection sederhana berbasis keyword.

Mode yang didukung:

- `qa`
- `summary`
- `action_plan`
- `checklist`
- `priority`
- `customer_service`

Potongan kode:

```python
def detect_intent(question: str, mode: str | None = "auto"):
    allowed_modes = {
        "qa",
        "summary",
        "action_plan",
        "checklist",
        "priority",
        "customer_service",
    }

    if mode and mode != "auto" and mode in allowed_modes:
        return mode
```

Jika user memilih mode manual, mode itu dipakai langsung. Jika `mode="auto"`, sistem membaca keyword dari pertanyaan.

Contoh keyword customer service:

```python
customer_service_keywords = [
    "komplain",
    "keluhan",
    "refund",
    "pengembalian dana",
    "barang rusak",
    "order",
    "pesanan",
    "garansi",
    "cancel",
    "customer service",
    "support",
]
```

Manfaat intent:

- Prompt bisa disesuaikan.
- Jawaban summary berbeda gaya dari action plan.
- Pertanyaan customer service diberi guardrail lebih ketat.

## 11. Handling Jika Context Tidak Ditemukan

Jika retrieval tidak menemukan chunk yang relevan:

```python
if not docs:
    return {
        "question": question,
        "context": "",
        "chat_history": state["chat_history"],
        "source": state.get("source"),
        "mode": mode,
        "intent": intent,
        "answer": build_no_context_answer(question),
        "sources": [],
    }
```

Lalu graph berhenti:

```python
def should_generate_answer(state: ChatState):
    if not state["context"]:
        return "end"
    
    return "generate"
```

Ini penting supaya model tidak dipanggil jika tidak ada context. Hasilnya chatbot tidak mengarang jawaban.

Contoh jawaban no-context bahasa Indonesia:

```text
Maaf, saya belum menemukan informasi yang relevan di knowledge saat ini.
Saya tidak ingin mengarang jawaban di luar dokumen.
Boleh kirim detail tambahan atau cek kanal support resmi untuk konfirmasi?
```

## 12. PDF dan Image Knowledge

Project tidak hanya membaca text. Project juga bisa membaca visual dari PDF dan image upload.

### PDF Text

PDF dibaca dengan `PyPDFLoader`:

```python
loader = PyPDFLoader(temp_file_path)
documents = loader.load()

text_chunks = split_documents(documents)
```

Setiap chunk diberi metadata:

```python
chunk.metadata["title"] = file.filename
chunk.metadata["source"] = file.filename
chunk.metadata["source_type"] = "pdf_text"
chunk.metadata["chunk_index"] = index
```

### Embedded Image PDF

Jika `analyze_images=True`, sistem mengambil gambar di dalam PDF:

```python
image_docs, embedded_images_found = extract_embedded_images_from_pdf(
    pdf_path=temp_file_path,
    filename=file.filename,
    max_images=max_images,
)
```

Gambar dianalisis oleh vision model:

```python
description = describe_pdf_image(
    image_base64=image_base64,
    page_number=page_index + 1,
    image_label=f"embedded-image-{image_index}",
)
```

Hasil analisis gambar disimpan sebagai `Document`, bukan menyimpan raw image.

Metadata visual:

```python
metadata={
    "title": filename,
    "source": filename,
    "source_type": "pdf_image",
    "page": page_index,
    "image_index": image_index,
    "chunk_index": image_index,
}
```

### Rendered Page Fallback

Jika halaman PDF minim text atau terlihat visual, halaman bisa dirender menjadi image dan dianalisis.

```python
rendered_page_docs = analyze_rendered_pages_to_documents(
    pdf_path=temp_file_path,
    filename=file.filename,
    max_pages=max_render_pages,
)
```

Source type untuk ini:

```text
pdf_page_image
```

### Standalone Image Upload

Image upload dianalisis dengan vision model:

```python
def analyze_uploaded_image_to_document(
    image_bytes: bytes,
    filename: str,
) -> Document:
```

Prompt vision meminta model membaca:

- receipt,
- invoice,
- form,
- screenshot,
- table,
- handwritten note,
- document photo.

Hasilnya disimpan sebagai knowledge:

```python
return Document(
    page_content=(
        f"Image analysis for uploaded image {filename}:\n"
        f"{description.strip()}"
    ),
    metadata={
        "title": filename,
        "source": filename,
        "source_type": "image",
        "page": None,
        "image_index": 1,
        "chunk_index": 0,
    },
)
```

## 13. Visual Question Handling

Jika user bertanya soal visual dan memilih source, sistem mengambil dokumen visual langsung dari database.

Keyword visual:

```python
visual_keywords = [
    "gambar",
    "diagram",
    "flowchart",
    "screenshot",
    "tampilan",
    "ui",
    "mockup",
    "chart",
    "grafik",
    "visual",
    "arsitektur",
    "architecture",
    "wireframe",
    "layout",
    "screen",
    "desain",
    "design",
    "form",
    "table",
    "tabel",
]
```

Query visual document:

```python
WHERE (
    cmetadata->>'source' IN :sources
    OR cmetadata->>'title' IN :sources
)
AND cmetadata->>'source_type' IN :source_types
```

Source type visual yang diambil:

```python
"source_types": ["pdf_image", "pdf_page_image", "image"]
```

Ini membuat pertanyaan seperti "jelaskan diagram di PDF ini" lebih mudah dijawab dari hasil analisis visual.

## 14. Source Tracking

Setiap jawaban mengembalikan daftar source.

Source diekstrak dari dokumen hasil retrieval:

```python
def extract_sources(docs):
    sources = []

    for doc in docs:
        metadata = doc.metadata or {}

        sources.append({
            "title": metadata.get("title"),
            "source": metadata.get("source"),
            "source_type": metadata.get("source_type"),
            "page": metadata.get("page"),
            "image_index": metadata.get("image_index"),
            "chunk_index": metadata.get("chunk_index"),
            "relevance_score": metadata.get("relevance_score"),
        })
```

Manfaat source tracking:

- User tahu jawaban berasal dari dokumen mana.
- Debugging retrieval lebih mudah.
- Frontend bisa menampilkan referensi.
- Bisa dicek apakah jawaban memakai source yang benar.

## 15. Guardrail Customer Service

Project punya guardrail supaya chatbot tidak membuat janji operasional yang tidak bisa dilakukan.

Contoh tindakan yang tidak boleh dijanjikan:

- menghubungi admin,
- mengirim WhatsApp/email,
- booking appointment,
- memproses refund,
- membatalkan order,
- membuat tiket,
- eskalasi ke pihak lain.

Potongan kode:

```python
UNSUPPORTED_ACTION_TERMS = [
    "menghubungi",
    "whatsapp",
    "booking",
    "appointment",
    "refund",
    "tiket",
    "eskalasi",
    "email",
]
```

Jawaban customer service dibersihkan di:

```python
return enforce_answer_capability_scope(
    answer=response.content,
    intent=intent,
    question=question,
)
```

Jika model sempat menawarkan tindakan yang tidak didukung, sentence tersebut dihapus dan diganti arahan aman:

```text
Jika perlu tindakan lanjutan, silakan hubungi kanal resmi yang tercantum di dokumen secara langsung.
```

## 16. Summary dan Structured Summary

Ringkasan dokumen dibuat di `chat_service.py`.

Summary biasa:

```python
def generate_document_summary(source: str, context: str):
```

Structured summary:

```python
def generate_structured_document_summary(source: str, context: str):
```

Structured summary meminta output JSON:

```json
{
  "overview": "Ringkasan singkat isi dokumen",
  "main_points": ["poin utama 1", "poin utama 2"],
  "features": ["fitur 1", "fitur 2"],
  "business_logic": ["logic 1", "logic 2"],
  "tech_stack": ["tech 1", "tech 2"],
  "risks_or_notes": ["catatan 1", "catatan 2"]
}
```

Jika model tidak mengembalikan JSON valid, sistem fallback:

```python
except json.JSONDecodeError:
    return {
        "overview": content,
        "main_points": [],
        "features": [],
        "business_logic": [],
        "tech_stack": [],
        "risks_or_notes": [
            "Model returned non-JSON response, fallback used."
        ]
    }
```

## 17. API Flow Lengkap

### Menambahkan Knowledge Text

```text
POST /knowledge
    ↓
validasi KnowledgeRequest
    ↓
buat Document
    ↓
split menjadi chunks
    ↓
buat embedding
    ↓
simpan ke PostgreSQL pgvector
```

### Upload PDF

```text
POST /knowledge/upload-pdf
    ↓
validasi file PDF
    ↓
simpan sementara ke temp file
    ↓
load text dengan PyPDFLoader
    ↓
split text menjadi chunks
    ↓
opsional: analisis embedded image
    ↓
opsional: render halaman visual
    ↓
simpan semua chunks ke pgvector
    ↓
hapus temp file
```

### Upload Image

```text
POST /knowledge/upload-image
    ↓
validasi file JPG/PNG/WEBP
    ↓
baca image bytes
    ↓
ubah ke base64 PNG
    ↓
analisis dengan vision model
    ↓
hasil analisis dibuat Document
    ↓
split dan simpan ke pgvector
```

### Chat

```text
POST /chat
    ↓
validasi ChatRequest
    ↓
simpan pesan user
    ↓
ambil chat history
    ↓
detect intent
    ↓
retrieve context dari pgvector
    ↓
jika context kosong, return no-context answer
    ↓
jika context ada, generate jawaban dengan OpenAI
    ↓
sanitize jawaban customer service
    ↓
simpan jawaban assistant
    ↓
return answer + intent + sources
```

## 18. Endpoint Summary

Daftar endpoint utama:

| Method | Endpoint | Fungsi |
| --- | --- | --- |
| GET | `/` | Health check |
| POST | `/chat` | Tanya chatbot |
| POST | `/knowledge` | Tambah knowledge text |
| POST | `/knowledge/upload-pdf` | Upload PDF sebagai knowledge |
| POST | `/knowledge/upload-image` | Upload image sebagai knowledge |
| GET | `/knowledge/debug-search` | Debug hasil vector search |
| GET | `/knowledge/sources` | List knowledge source |
| GET | `/knowledge/summary` | Ringkas satu source |
| GET | `/knowledge/structured-summary` | Ringkas source sebagai JSON |
| DELETE | `/knowledge/source` | Hapus source |

## 19. Cara Menjalankan Project

Start database:

```bash
docker compose up -d
```

Aktifkan virtual environment:

```bash
venv\Scripts\activate
```

Install dependency:

```bash
pip install -r requirements.txt
```

Jalankan backend:

```bash
uvicorn app.main:app --reload
```

Buka Swagger:

```text
http://127.0.0.1:8000/docs
```

Jalankan frontend:

```bash
cd frontend
npm install
npm run dev
```

Frontend berjalan di:

```text
http://127.0.0.1:3000
```

## 20. Cara Verifikasi

Run unit/API test:

```bash
.\venv\Scripts\python.exe -m unittest tests.test_api tests.test_graph_service tests.test_vector_service
```

Run syntax check:

```bash
.\venv\Scripts\python.exe -m py_compile app\main.py app\config.py app\routers\chat.py app\routers\knowledge.py app\services\graph_service.py app\services\vector_service.py app\services\chat_service.py app\services\vision_service.py
```

Manual test health check:

```bash
curl http://127.0.0.1:8000/
```

Expected response:

```json
{
  "message": "AI Chatbot API is running"
}
```

Manual test add knowledge:

```bash
curl -X POST http://127.0.0.1:8000/knowledge \
  -H "Content-Type: application/json" \
  -d "{\"title\":\"FAQ\",\"content\":\"POINTS adalah sistem reward pelanggan.\"}"
```

Manual test chat:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d "{\"session_id\":\"user_001\",\"message\":\"Apa itu POINTS?\"}"
```

## 21. Catatan Penting

- Project ini bukan chatbot bebas. Jawaban diarahkan untuk selalu berdasarkan dokumen.
- Jika tidak ada context relevan, graph berhenti sebelum memanggil LLM.
- Untuk image dan PDF visual, project menyimpan hasil analisis vision model sebagai text knowledge.
- Source metadata sangat penting karena dipakai untuk filter, debug, dan referensi jawaban.
- `OPENAI_API_KEY` harus punya quota aktif. Jika quota habis, `/chat` bisa mengembalikan `503`.
- `.env`, `venv/`, `tasks/`, dan cache Python sudah sebaiknya masuk `.gitignore`.
- Table chat dibuat dari SQLAlchemy model, sedangkan table/vector collection PGVector dikelola oleh LangChain PGVector.

## 22. Ringkasan Arsitektur

```text
Frontend Next.js
    ↓ HTTP
FastAPI Routers
    ↓
Schemas + Services
    ↓
LangGraph Chat Flow
    ↓
Vector Retrieval dari PostgreSQL pgvector
    ↓
OpenAI Chat Model
    ↓
FastAPI Response
```

Arsitektur ini memisahkan tanggung jawab dengan cukup jelas:

- Router menangani HTTP.
- Schema menangani validasi data.
- Service menangani business logic.
- Vector service menangani knowledge store.
- Graph service menangani alur RAG.
- Chat service menangani prompt dan LLM.
- Vision service menangani analisis visual.
- Database model menangani chat history.
