import unittest
from unittest.mock import patch

from app.services.chat_service import build_system_prompt, enforce_answer_capability_scope
from app.services.graph_service import detect_intent, retrieve_context_node, run_chatbot_graph


class RetrieveContextNodeTest(unittest.TestCase):
    def test_returns_empty_sources_when_no_docs_are_found(self):
        state = {
            "question": "apa yang tidak ada di dokumen?",
            "context": "",
            "chat_history": "",
            "source": None,
            "answer": "",
            "sources": [],
        }

        with patch("app.services.graph_service.search_relevant_docs", return_value=[]):
            result = retrieve_context_node(state)

        self.assertEqual(
            result["answer"],
            (
                "Maaf, saya belum menemukan informasi yang relevan di knowledge saat ini. "
                "Saya tidak ingin mengarang jawaban di luar dokumen. "
                "Boleh kirim detail tambahan atau cek kanal support resmi untuk konfirmasi?"
            ),
        )
        self.assertEqual(result["context"], "")
        self.assertEqual(result["sources"], [])

    def test_run_chatbot_graph_handles_empty_search_results(self):
        with patch("app.services.graph_service.search_relevant_docs", return_value=[]):
            result = run_chatbot_graph(
                question="apa yang tidak ada di dokumen?",
                chat_history="",
            )

        self.assertEqual(
            result,
            {
                "answer": (
                    "Maaf, saya belum menemukan informasi yang relevan di knowledge saat ini. "
                    "Saya tidak ingin mengarang jawaban di luar dokumen. "
                    "Boleh kirim detail tambahan atau cek kanal support resmi untuk konfirmasi?"
                ),
                "intent": "qa",
                "sources": [],
            },
        )

    def test_run_chatbot_graph_accepts_customer_service_mode(self):
        with patch("app.services.graph_service.search_relevant_docs", return_value=[]):
            result = run_chatbot_graph(
                question="Pesanan saya rusak, bisa bantu?",
                chat_history="",
                mode="customer_service",
            )

        self.assertEqual(result["intent"], "customer_service")
        self.assertIn("tidak ingin mengarang", result["answer"])
        self.assertEqual(result["sources"], [])


class DetectIntentTest(unittest.TestCase):
    def test_detect_intent_accepts_explicit_customer_service_mode(self):
        self.assertEqual(
            detect_intent("Apa status pesanan saya?", mode="customer_service"),
            "customer_service",
        )

    def test_auto_detects_customer_service_questions(self):
        questions = [
            "Saya mau komplain karena barang rusak.",
            "Can I get a refund for this damaged order?",
            "Tolong bantu cek garansi produk ini.",
            "I am not satisfied and need support.",
        ]

        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(detect_intent(question), "customer_service")

    def test_auto_keeps_existing_non_support_intents(self):
        self.assertEqual(detect_intent("Tolong ringkas dokumen ini"), "summary")
        self.assertEqual(detect_intent("Can you help me summarize this document?"), "summary")
        self.assertEqual(
            detect_intent("Apa saja checklist persiapan dari dokumen?"),
            "checklist",
        )
        self.assertEqual(detect_intent("Mulai dari mana dulu?"), "priority")


class SystemPromptTest(unittest.TestCase):
    def test_customer_service_prompt_contains_business_policy_rules(self):
        prompt = build_system_prompt("customer_service")

        self.assertIn("bahasa yang sama", prompt)
        self.assertIn("lembut", prompt)
        self.assertIn("Jangan mengarang", prompt)
        self.assertIn("Jangan menjanjikan refund", prompt)
        self.assertIn("Scope kemampuan chatbot", prompt)
        self.assertIn("Jangan menawarkan", prompt)
        self.assertIn("menghubungi admin", prompt)
        self.assertIn("membuat appointment atau booking", prompt)
        self.assertIn("data pribadi", prompt)
        self.assertIn("customer service", prompt)
        self.assertIn("next step", prompt)

    def test_customer_service_scope_removes_unsupported_contact_offer(self):
        answer = (
            "Berdasarkan dokumen, Mawar Dental melayani pasien dengan sistem appointment. "
            "Untuk hari libur selain Minggu, biasanya klinik tutup kecuali ada info darurat melalui WhatsApp admin. "
            "Apakah Anda ingin saya bantu untuk menghubungi mereka atau ada hal lain yang bisa saya bantu?"
        )

        result = enforce_answer_capability_scope(
            answer=answer,
            intent="customer_service",
            question="Apakah bisa booking saat hari libur?",
        )

        self.assertIn("Mawar Dental melayani pasien", result)
        self.assertIn("WhatsApp admin", result)
        self.assertNotIn("saya bantu untuk menghubungi", result)

    def test_customer_service_scope_adds_guidance_when_offer_is_removed(self):
        answer = (
            "Saya paham kendalanya. "
            "Apakah Anda ingin saya bantu booking appointment untuk hari Minggu?"
        )

        result = enforce_answer_capability_scope(
            answer=answer,
            intent="customer_service",
            question="Saya ingin booking hari Minggu",
        )

        self.assertEqual(
            result,
            (
                "Saya paham kendalanya. Jika perlu tindakan lanjutan, "
                "silakan hubungi kanal resmi yang tercantum di dokumen secara langsung."
            ),
        )

    def test_non_customer_service_answer_is_not_sanitized(self):
        answer = "Saya akan membuat action plan berdasarkan dokumen."

        result = enforce_answer_capability_scope(
            answer=answer,
            intent="action_plan",
            question="Buatkan action plan",
        )

        self.assertEqual(result, answer)


if __name__ == "__main__":
    unittest.main()
