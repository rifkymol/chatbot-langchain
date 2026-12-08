import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.documents import Document

from app.services.vector_service import add_image_to_vector_store
from app.services.vector_service import build_search_kwargs


class BuildSearchKwargsTest(unittest.TestCase):
    def test_source_filter_is_json_serializable(self):
        search_kwargs = build_search_kwargs(
            query="apa isi dokumen?",
            k=4,
            source="manual.pdf",
        )

        self.assertEqual(
            search_kwargs["filter"],
            {
                "$or": [
                    {"source": {"$eq": "manual.pdf"}},
                    {"title": {"$eq": "manual.pdf"}},
                ]
            },
        )
        json.dumps(search_kwargs["filter"])

    def test_blank_source_does_not_add_filter(self):
        search_kwargs = build_search_kwargs(
            query="apa isi dokumen?",
            k=4,
            source="   ",
        )

        self.assertNotIn("filter", search_kwargs)

    def test_multiple_sources_build_or_filter(self):
        search_kwargs = build_search_kwargs(
            query="apa isi dokumen?",
            k=4,
            source=["manual.pdf", "faq.pdf"],
        )

        self.assertEqual(
            search_kwargs["filter"],
            {
                "$or": [
                    {"source": {"$eq": "manual.pdf"}},
                    {"title": {"$eq": "manual.pdf"}},
                    {"source": {"$eq": "faq.pdf"}},
                    {"title": {"$eq": "faq.pdf"}},
                ]
            },
        )
        json.dumps(search_kwargs["filter"])


class AddImageToVectorStoreTest(unittest.IsolatedAsyncioTestCase):
    async def test_add_image_stores_vision_analysis_as_image_knowledge(self):
        file = SimpleNamespace(
            filename="receipt.jpg",
            content_type="image/jpeg",
            read=AsyncMock(return_value=b"image bytes"),
        )
        analyzed_document = Document(
            page_content="Image analysis for uploaded image receipt.jpg:\nTotal: 12000",
            metadata={
                "title": "receipt.jpg",
                "source": "receipt.jpg",
                "source_type": "image",
                "image_index": 1,
                "chunk_index": 0,
            },
        )
        vector_store = Mock()

        with (
            patch(
                "app.services.vector_service.analyze_uploaded_image_to_document",
                return_value=analyzed_document,
            ) as analyze_image,
            patch("app.services.vector_service.get_vector_store", return_value=vector_store),
        ):
            result = await add_image_to_vector_store(file)

        self.assertEqual(
            result,
            {
                "message": "Image uploaded successfully",
                "type": "image",
                "filename": "receipt.jpg",
                "chunks": 1,
            },
        )
        analyze_image.assert_called_once_with(
            image_bytes=b"image bytes",
            filename="receipt.jpg",
        )
        vector_store.add_documents.assert_called_once()
        stored_docs = vector_store.add_documents.call_args.args[0]
        self.assertEqual(stored_docs[0].metadata["source_type"], "image")
        self.assertEqual(stored_docs[0].metadata["source"], "receipt.jpg")

    async def test_add_image_rejects_non_image_files(self):
        file = SimpleNamespace(
            filename="notes.txt",
            content_type="text/plain",
            read=AsyncMock(return_value=b"not image"),
        )

        with self.assertRaisesRegex(ValueError, "Only JPG, PNG, and WEBP"):
            await add_image_to_vector_store(file)


if __name__ == "__main__":
    unittest.main()
