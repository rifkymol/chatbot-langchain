import os
import tempfile
from typing import List

from fastapi import UploadFile
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.database import engine
from sqlalchemy import text, bindparam
from app.services.vision_service import (
    extract_embedded_images_from_pdf,
    analyze_rendered_pages_to_documents,
    analyze_uploaded_image_to_document,
)

from app.config import (
    DATABASE_URL,
    COLLECTION_NAME,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_EMBEDDING_MODEL,
)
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

def split_documents(documents: List[Document]):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    return splitter.split_documents(documents)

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

    return {
        "message": "Knowledge added successfully",
        "type": "text",
        "chunks": len(docs)
    }

async def add_image_to_vector_store(file: UploadFile):
    allowed_content_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }
    allowed_extensions = (".jpg", ".jpeg", ".png", ".webp")
    filename = file.filename or "uploaded-image"
    content_type = (file.content_type or "").lower()

    if (
        content_type not in allowed_content_types
        and not filename.lower().endswith(allowed_extensions)
    ):
        raise ValueError("Only JPG, PNG, and WEBP image files are allowed")

    image_bytes = await file.read()

    if not image_bytes:
        raise ValueError("Uploaded image is empty")

    image_document = analyze_uploaded_image_to_document(
        image_bytes=image_bytes,
        filename=filename,
    )

    docs = split_documents([image_document])

    for index, chunk in enumerate(docs):
        chunk.metadata["title"] = filename
        chunk.metadata["source"] = filename
        chunk.metadata["source_type"] = "image"
        chunk.metadata["image_index"] = 1
        chunk.metadata["chunk_index"] = index

    vector_store = get_vector_store()
    vector_store.add_documents(docs)

    return {
        "message": "Image uploaded successfully",
        "type": "image",
        "filename": filename,
        "chunks": len(docs),
    }

async def add_pdf_to_vector_store(
    file: UploadFile,
    analyze_images: bool = False,
    max_images: int | None = None,
    fallback_render_pages: bool = False,
    max_render_pages: int = 3,
):
    if not file.filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are allowed")
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        content = await file.read()
        temp_file.write(content)
        temp_file_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_file_path)
        documents = loader.load()

        text_chunks = split_documents(documents)

        for index, chunk in enumerate(text_chunks):
            chunk.metadata["title"] = file.filename
            chunk.metadata["source"] = file.filename
            chunk.metadata["source_type"] = "pdf_text"
            chunk.metadata["chunk_index"] = index
        
        docs_to_store = list(text_chunks)

        embedded_images_found = 0
        image_analysis_chunks = 0
        fallback_page_analysis_chunks = 0

        if analyze_images:
            image_docs, embedded_images_found = extract_embedded_images_from_pdf(
                pdf_path=temp_file_path,
                filename=file.filename,
                max_images=max_images,
            )

            docs_to_store.extend(image_docs)
            image_analysis_chunks = len(image_docs)

            if analyze_images and fallback_render_pages:
                rendered_page_docs = analyze_rendered_pages_to_documents(
                    pdf_path=temp_file_path,
                    filename=file.filename,
                    max_pages=max_render_pages,
                )

                docs_to_store.extend(rendered_page_docs)
                fallback_page_analysis_chunks = len(rendered_page_docs)

        vector_store = get_vector_store()
        vector_store.add_documents(docs_to_store)

        return {
            "message": "PDF uploaded successfully",
            "type": "pdf",
            "filename": file.filename,
            "pages": len(documents),
            "text_chunks": len(text_chunks),
            "embedded_images_found": embedded_images_found,
            "image_analysis_chunks": image_analysis_chunks,
            "fallback_page_analysis_chunks": fallback_page_analysis_chunks,
            "total_chunks": len(docs_to_store),
            "analyze_images": analyze_images,
            "fallback_render_pages": fallback_render_pages,
        }
    
    finally:
        os.remove(temp_file_path)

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

    filtered_docs = []

    for doc, score in results:
        doc.metadata["relevance_score"] = score

        if score >= min_score:
            filtered_docs.append(doc)

    return filtered_docs

def build_search_kwargs(
    query: str,
    k: int=8,
    source: str | list[str] | None = None
):
    search_kwargs = {
        "query": query,
        "k": k,
    }

    if isinstance(source, str):
        sources = [item.strip() for item in source.split(",") if item.strip()]
    else:
        sources = [
            item.strip()
            for item in (source or [])
            if item and item.strip()
        ]

    if sources:
        source_filters = []

        for item in sources:
            source_filters.extend([
                {"source": {"$eq": item}},
                {"title": {"$eq": item}},
            ])

        search_kwargs["filter"] = {
            "$or": source_filters
        }

    return search_kwargs

def normalize_sources(source: str | list[str] | None) -> list[str]:
    if isinstance(source, str):
        return [
            item.strip()
            for item in source.split(",")
            if item.strip()
        ]

    return [
        item.strip()
        for item in (source or [])
        if item and item.strip()
    ]


def get_visual_documents_by_source(
    source: str | list[str] | None,
    limit: int = 30,
):
    sources = normalize_sources(source)

    if not sources:
        return []

    query = text("""
        SELECT
            document,
            cmetadata
        FROM langchain_pg_embedding
        WHERE (
            cmetadata->>'source' IN :sources
            OR cmetadata->>'title' IN :sources
        )
        AND cmetadata->>'source_type' IN :source_types
        ORDER BY
            cmetadata->>'source',
            CAST(COALESCE(cmetadata->>'page', '0') AS INTEGER),
            CAST(COALESCE(cmetadata->>'image_index', '0') AS INTEGER),
            CAST(COALESCE(cmetadata->>'chunk_index', '0') AS INTEGER)
        LIMIT :limit
    """).bindparams(
        bindparam("sources", expanding=True),
        bindparam("source_types", expanding=True),
    )

    with engine.connect() as connection:
        result = connection.execute(
            query,
            {
                "sources": sources,
                "source_types": ["pdf_image", "pdf_page_image", "image"],
                "limit": limit,
            }
        )

        docs = []

        for row in result:
            item = row._mapping

            docs.append(
                Document(
                    page_content=item["document"],
                    metadata=item["cmetadata"],
                )
            )

    return docs

def list_knowledge_sources():
    with engine.connect() as connection:
        result = connection.execute(text("""
            SELECT
                cmetadata->>'title' AS title,
                COALESCE(cmetadata->>'source', cmetadata->>'title') AS source,
                MIN(cmetadata->>'source_type') AS source_type,
                COUNT(*) AS chunks
            FROM langchain_pg_embedding
            GROUP BY
                cmetadata->>'title',
                COALESCE(cmetadata->>'source', cmetadata->>'title')
            ORDER BY title;
        """))

        sources = []

        for row in result:
            item = row._mapping

            sources.append({
                "title": item["title"],
                "source": item["source"],
                "source_type": item["source_type"],
                "chunks": item["chunks"],
            })

    return {
        "count": len(sources),
        "sources": sources
    }

def delete_knowledge_by_source(source: str):
    if not source or not source.strip():
        raise ValueError("Source is required")
    
    source = source.strip()

    with engine.begin() as connection:
        result = connection.execute(
            text("""
                DELETE FROM langchain_pg_embedding
                WHERE cmetadata->>'source' = :source
                OR    cmetadata->>'title' = :source
            """),
            {"source": source}
        )

        deleted_chunks = result.rowcount

    return {
        "message": "Knowledge source is deleted successfully",
        "source": source,
        "deleted_chunks": deleted_chunks
    }

def get_documents_by_source(source: str, limit: int = 20):
    if not source or not source.strip():
        raise ValueError("Source is required")
    
    source = source.strip()

    with engine.connect() as connection:
        result = connection.execute(
            text("""
                SELECT
                    document,
                    cmetadata
                FROM langchain_pg_embedding
                WHERE cmetadata->>'source' = :source
                   OR cmetadata->>'title' = :source
                ORDER BY
                    CAST(COALESCE(cmetadata->>'chunk_index', '0') AS INTEGER)
                LIMIT :limit
            """),
            {
                "source": source,
                "limit": limit
            }
        )

        docs = []

        for row in result:
            item = row._mapping

            docs.append({
                "content": item["document"],
                "metadata": item["cmetadata"],
            })

    return docs
