import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from backend.main import app
import backend.routes as api_routes
from src.chunking import chunk_documents
from src.config import Settings, get_settings
import src.embeddings as emb_mod
from src.loaders import load_documents
import src.rag_chain as rag_chain
import src.router as router
import src.vectorstore as vs_mod


class _DummyEmbeddings(Embeddings):
    """Deterministic lightweight embeddings for testing FAISS without network/torch."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        length = float(len(text) or 1)
        has_leave = 1.0 if "leave" in text.lower() else 0.0
        has_price = 1.0 if "price" in text.lower() else 0.0
        return [has_leave, has_price, min(length / 500.0, 1.0), 0.5]


def _make_docx_bytes(paragraph_text: str) -> bytes:
    buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_paragraph(paragraph_text)
    doc.save(buf)
    return buf.getvalue()


class CloudAndSessionTests(unittest.TestCase):
    def tearDown(self):
        get_settings.cache_clear()
        emb_mod.get_embedding_model.cache_clear()
        rag_chain.get_llm.cache_clear()
        router.get_router_llm.cache_clear()
        vs_mod.invalidate_vector_store_cache()

    def test_settings_resolve_provider_keys_and_display_names(self):
        cfg = Settings(
            llm_provider="openai",
            llm_base_url="https://api.groq.com/openai/v1",
            llm_model="llama-3.3-70b-versatile",
            embedding_provider="google_genai",
            embedding_model="models/gemini-embedding-001",
            _env_file=None,
        )
        with patch.dict("os.environ", {"GROQ_API_KEY": "gsk_test", "GEMINI_API_KEY": "gem_test"}):
            self.assertEqual(cfg.resolved_llm_api_key, "gsk_test")
            self.assertEqual(cfg.resolved_embedding_api_key, "gem_test")

        with patch("src.rag_chain.get_settings", return_value=cfg), patch(
            "src.embeddings.get_settings", return_value=cfg
        ):
            self.assertEqual(rag_chain.get_llm_display_name(), "Groq / llama-3.3-70b-versatile")
            self.assertEqual(
                emb_mod.get_embedding_display_name(), "Gemini / models/gemini-embedding-001"
            )

    def test_lightweight_docx_loader_and_chunker(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc_path = Path(tmp) / "policy.docx"
            doc_path.write_bytes(
                _make_docx_bytes("Employees receive 20 days of annual leave each year.")
            )
            cfg = Settings(parser_mode="lightweight", _env_file=None)
            with patch("src.loaders.get_settings", return_value=cfg), patch(
                "src.chunking.get_settings", return_value=cfg
            ):
                loaded = load_documents(tmp)
                chunks = chunk_documents(loaded)

            self.assertEqual(len(loaded), 1)
            self.assertGreaterEqual(len(chunks), 1)
            self.assertIn("20 days of annual leave", chunks[0].page_content)
            self.assertEqual(chunks[0].metadata["filename"], "policy.docx")

    def test_per_session_upload_ingest_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = Settings(
                parser_mode="lightweight",
                sessions_dir=tmp_path / "sessions",
                documents_dir=tmp_path / "default_docs",
                vectorstore_dir=tmp_path / "default_vs",
                retriever_score_threshold=0.0,
                _env_file=None,
            )

            client = TestClient(app)
            session_a = {"X-Session-Id": "user_session_aaa111"}
            session_b = {"X-Session-Id": "user_session_bbb222"}

            with (
                patch("backend.routes.get_settings", return_value=cfg),
                patch("src.rag_chain.get_settings", return_value=cfg),
                patch("src.loaders.get_settings", return_value=cfg),
                patch("src.chunking.get_settings", return_value=cfg),
                patch("src.vectorstore.get_embedding_model", return_value=_DummyEmbeddings()),
            ):
                # Invalid session ID is rejected
                bad = client.get("/health", headers={"X-Session-Id": "../bad"})
                self.assertEqual(bad.status_code, 400)

                # Upload doc only to session A
                up = client.post(
                    "/documents",
                    headers=session_a,
                    files=[
                        (
                            "files",
                            (
                                "leave.docx",
                                _make_docx_bytes("Annual leave allowance is 22 days."),
                                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            ),
                        )
                    ],
                )
                self.assertEqual(up.status_code, 200)
                self.assertEqual(up.json()["saved"], ["leave.docx"])

                # Session A sees 1 doc; Session B sees 0 docs
                self.assertEqual(client.get("/health", headers=session_a).json()["document_count"], 1)
                self.assertEqual(client.get("/health", headers=session_b).json()["document_count"], 0)

                # Build index for Session A synchronously via TestClient background task
                ingest = client.post("/ingest", headers=session_a, json={"rebuild": False})
                self.assertEqual(ingest.status_code, 202)
                status = client.get("/ingest/status", headers=session_a).json()
                self.assertEqual(status["state"], "done")
                self.assertTrue(client.get("/health", headers=session_a).json()["index_exists"])
                self.assertFalse(client.get("/health", headers=session_b).json()["index_exists"])

                # Session B cannot query docs yet (409), while Session A succeeds
                with patch.object(
                    rag_chain,
                    "get_llm",
                    return_value=type(
                        "FakeLLM",
                        (),
                        {"invoke": lambda _self, _p: type("Msg", (), {"content": "22 days."})()},
                    )(),
                ):
                    ok_a = client.post(
                        "/query",
                        headers=session_a,
                        json={"question": "What is the annual leave allowance?", "route": "rag_query"},
                    )
                    self.assertEqual(ok_a.status_code, 200)
                    self.assertEqual(ok_a.json()["sources"][0]["filename"], "leave.docx")

                    miss_b = client.post(
                        "/query",
                        headers=session_b,
                        json={"question": "What is the annual leave allowance?", "route": "rag_query"},
                    )
                    self.assertEqual(miss_b.status_code, 409)


if __name__ == "__main__":
    unittest.main()
