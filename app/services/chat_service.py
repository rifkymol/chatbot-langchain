from sqlalchemy.orm import Session
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
import json
import re

from app.models import ChatMessage
from app.config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_CHAT_MODEL


# llm = ChatOpenAI(model="gpt-5-nano", temperature=0.2)
llm = ChatOpenAI(
    model=OPENAI_CHAT_MODEL,
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
    temperature=0.2,
)


UNSUPPORTED_ACTION_TERMS = [
    "menghubungi",
    "hubungi",
    "kontak",
    "mengontak",
    "menelpon",
    "menelepon",
    "telepon",
    "whatsapp",
    " wa ",
    "booking",
    "buat janji",
    "membuat janji",
    "appointment",
    "jadwalkan",
    "menjadwalkan",
    "schedule",
    "book",
    "cancel",
    "batalkan",
    "membatalkan",
    "refund",
    "pengembalian dana",
    "memproses",
    "proseskan",
    "tiket",
    "ticket",
    "eskalasi",
    "escalate",
    "meneruskan",
    "forward",
    "email",
    "kirim pesan",
    "mengirim pesan",
]

ASSISTANT_ACTION_OFFER_TERMS = [
    "saya bantu",
    "aku bantu",
    "kami bantu",
    "saya akan",
    "aku akan",
    "kami akan",
    "bisa saya",
    "dapat saya",
    "let me",
    "i can",
    "i will",
    "we can",
    "we will",
    "would you like me to",
    "do you want me to",
]

NEGATED_CAPABILITY_TERMS = [
    "saya tidak bisa",
    "saya tidak dapat",
    "aku tidak bisa",
    "aku tidak dapat",
    "kami tidak bisa",
    "kami tidak dapat",
    "belum bisa",
    "tidak memiliki akses",
    "cannot",
    "can't",
    "do not have access",
]


def save_message(db: Session, session_id: str, role: str, content: str):
    message = ChatMessage(
        session_id=session_id,
        role=role,
        content=content
    )
    db.add(message)
    db.commit()
    db.refresh(message)
    return message

def get_chat_history(db: Session, session_id: str, limit: int = 10):
    return (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(limit)
        .all()
    )

def is_likely_indonesian(question: str):
    lowered_question = question.lower()
    indonesian_keywords = [
        "apa",
        "saya",
        "aku",
        "tidak",
        "nggak",
        "gak",
        "belum",
        "dokumen",
        "tolong",
        "bantu",
        "pesanan",
        "barang",
        "refund",
        "garansi",
        "komplain",
        "keluhan",
    ]

    return any(keyword in lowered_question for keyword in indonesian_keywords)

def is_unsupported_action_offer(sentence: str):
    normalized = f" {sentence.lower()} "

    if any(term in normalized for term in NEGATED_CAPABILITY_TERMS):
        return False

    has_assistant_offer = any(
        term in normalized for term in ASSISTANT_ACTION_OFFER_TERMS
    )
    has_unsupported_action = any(
        term in normalized for term in UNSUPPORTED_ACTION_TERMS
    )

    return has_assistant_offer and has_unsupported_action

def split_answer_sentences(answer: str):
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", answer.strip())
        if sentence.strip()
    ]

def has_official_channel_guidance(answer: str):
    normalized = answer.lower()
    guidance_terms = [
        "hubungi",
        "kontak",
        "kanal resmi",
        "official support",
        "official channel",
        "contact",
    ]

    return any(term in normalized for term in guidance_terms)

def build_capability_scope_guidance(question: str):
    if is_likely_indonesian(question):
        return (
            "Jika perlu tindakan lanjutan, silakan hubungi kanal resmi yang "
            "tercantum di dokumen secara langsung."
        )

    return (
        "If follow-up action is needed, please contact the official channel "
        "listed in the document directly."
    )

def enforce_answer_capability_scope(
    answer: str,
    intent: str,
    question: str,
):
    if intent != "customer_service":
        return answer

    kept_sentences = []
    removed_unsupported_offer = False

    for sentence in split_answer_sentences(answer):
        if is_unsupported_action_offer(sentence):
            removed_unsupported_offer = True
            continue

        kept_sentences.append(sentence)

    if not removed_unsupported_offer:
        return answer

    cleaned_answer = " ".join(kept_sentences).strip()
    guidance = build_capability_scope_guidance(question)

    if not cleaned_answer:
        return guidance

    if has_official_channel_guidance(cleaned_answer):
        return cleaned_answer

    return f"{cleaned_answer} {guidance}"

def build_system_prompt(intent: str):
    base_rule = (
        "Kamu adalah AI assistant untuk membantu user memahami dan mendiskusikan dokumen. "
        "Gunakan bahasa yang sama dengan user secara natural. "
        "Jawab dengan nada customer service yang lembut, sopan, memahami, tenang, dan tidak defensif. "
        "Jawab hanya berdasarkan context dokumen yang diberikan. "
        "Context bisa berasal dari teks PDF, hasil analisis embedded image PDF, atau hasil analisis rendered page PDF. "
        "Jika context berisi source_type pdf_image atau pdf_page_image, gunakan context itu untuk menjawab pertanyaan tentang gambar, diagram, screenshot, UI, tabel, layout, atau visual. "
        "Saat menjawab pertanyaan visual, sebutkan halaman dan jenis visual jika tersedia. "
        "Gunakan chat history hanya untuk memahami maksud pertanyaan lanjutan. "
        "Jika informasi tidak ada di context dokumen, katakan bahwa informasi tersebut tidak ditemukan di dokumen. "
        "Jangan mengarang requirement, kebijakan, janji, atau fakta baru di luar dokumen. "
        "Jangan menjanjikan refund, diskon, garansi, deadline, perubahan akun, atau hasil bisnis lain kecuali tertulis jelas di context. "
        "Scope kemampuan chatbot hanya menjelaskan informasi dari dokumen, merangkum, dan menyarankan langkah yang dapat dilakukan user sendiri. "
        "Jangan menawarkan atau mengisyaratkan bahwa kamu dapat menghubungi admin, klinik, perusahaan, atau pihak eksternal; mengirim WhatsApp, email, atau pesan; membuat appointment atau booking; memproses refund, pembatalan, garansi, tiket, atau eskalasi; maupun menjalankan tindakan eksternal lain untuk user. "
        "Jika tindakan eksternal diperlukan, arahkan user untuk melakukannya sendiri melalui kanal resmi yang tercantum di dokumen. "
        "Minta data pribadi atau sensitif seminimal mungkin, dan arahkan ke kanal resmi untuk urusan akun yang privat. "
        "Jika user marah atau kecewa, akui perasaannya dengan empati tanpa menyalahkan user atau pihak lain. "
    )

    if intent == "action_plan":
        return (
            base_rule +
            "Fokus jawabanmu pada apa yang diminta dokumen, langkah yang perlu dilakukan, "
            "dan urutan tindakan praktis."
        )

    if intent == "checklist":
        return (
            base_rule +
            "Fokus jawabanmu pada checklist persiapan yang perlu dilakukan user berdasarkan dokumen."
        )

    if intent == "priority":
        return (
            base_rule +
            "Fokus jawabanmu pada prioritas: apa yang sebaiknya dilakukan dulu, berikutnya, dan terakhir."
        )

    if intent == "summary":
        return (
            base_rule +
            "Fokus jawabanmu pada ringkasan isi utama dokumen secara jelas dan padat."
        )

    if intent == "customer_service":
        return (
            base_rule +
            "Bertindak seperti customer service yang etis dan membantu. "
            "Mulai dengan empati singkat jika user menyampaikan masalah atau keluhan. "
            "Berikan jawaban langsung berdasarkan dokumen, jelaskan batasan jika informasi tidak tersedia, "
            "lalu tutup dengan next step yang jelas dan aman. "
            "Next step harus berupa tindakan yang user lakukan sendiri, bukan tindakan yang kamu janjikan akan lakukan. "
            "Jangan membuat komitmen bisnis, keputusan pengecualian, atau tindakan operasional atas nama perusahaan."
        )

    return (
        base_rule +
        "Jawab pertanyaan user secara langsung berdasarkan dokumen."
    )


def generate_answer(
    question: str,
    context: str,
    chat_history: str = "",
    intent: str = "qa"
):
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
    return enforce_answer_capability_scope(
        answer=response.content,
        intent=intent,
        question=question,
    )

def generate_document_summary(source: str, context: str):
    message = [
        SystemMessage(
            content=(
                "kamu adalah AI assistant yang akan merangkum dokumen."
                "Buat ringkasan yang jelas, padat, dan hanya berdasarkan context dokumen"
                "Jangan menambahkan informasi di luar dokumen"
            )
        ),
        HumanMessage(
            content=f"""
Source:
{source}

Context Dokumen:
{context}

Tolong buat ringkasan isi utama dokumen ini!
"""
        )
    ]

    response = llm.invoke(message)
    return response.content

def generate_structured_document_summary(source: str, context: str):
    messages = [
        SystemMessage(
            content=(
                "Kamu adalah AI assistant yang menganalisis dokumen. "
                "Jawab hanya berdasarkan context dokumen. "
                "Jangan menambahkan informasi dari luar dokumen. "
                "Balas hanya dalam format JSON valid tanpa markdown."
            )
        ),
        HumanMessage(
            content=f"""
Source:
{source}

Context Dokumen:
{context}

Buat structured summary dalam format JSON valid dengan struktur berikut:
{{
  "overview": "Ringkasan singkat isi dokumen",
  "main_points": ["poin utama 1", "poin utama 2"],
  "features": ["fitur 1", "fitur 2"],
  "business_logic": ["logic 1", "logic 2"],
  "tech_stack": ["tech 1", "tech 2"],
  "risks_or_notes": ["catatan 1", "catatan 2"]
}}

Jika bagian tertentu tidak ditemukan di dokumen, gunakan array kosong [].
"""
        )
    ]

    response = llm.invoke(messages)
    content = response.content.strip()

    try:
        return json.loads(content)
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
