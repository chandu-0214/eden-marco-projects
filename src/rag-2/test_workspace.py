import unittest
from pathlib import Path
from unittest.mock import patch

from langchain.messages import AIMessage, ToolMessage
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

import app
import ingestion


class WorkspaceTests(unittest.TestCase):
    def test_ingestion_tags_chunks_and_reports_progress(self):
        stored = []
        events = []
        doc = Document(page_content="A useful page", metadata={"source": "old"})
        with (
            patch.object(ingestion, "WebBaseLoader") as loader,
            patch.object(ingestion, "OpenAIEmbeddings"),
            patch.object(ingestion, "PineconeVectorStore") as store,
        ):
            loader.return_value.load.return_value = [doc]
            store.return_value.add_documents.side_effect = stored.extend
            result = ingestion.load_and_store_documents(
                "https://example.com", lambda title, detail: events.append(title)
            )
        self.assertEqual(result["chunks"], 1)
        self.assertEqual(stored[0].metadata["rag_session"], result["source_id"])
        self.assertEqual(stored[0].metadata["source"], "https://example.com")
        self.assertIn("Indexing passages", events)
        self.assertEqual(events[-1], "Website ready")

    def test_empty_page_is_not_indexed(self):
        with patch.object(ingestion, "WebBaseLoader") as loader:
            loader.return_value.load.return_value = [Document(page_content=" ")]
            with self.assertRaisesRegex(ValueError, "readable text"):
                ingestion.load_and_store_documents("https://example.com")

    def test_agent_retrieval_is_scoped_to_ingestion(self):
        doc = Document(page_content="Evidence", metadata={"source": "https://example.com"})
        events = []

        def fake_agent(_model, tools, **_kwargs):
            class Agent:
                def stream(self, _input, **_options):
                    content, docs = tools[0].func("specific search")
                    yield {"tools": {"messages": [
                        ToolMessage(content=content, artifact=docs, tool_call_id="1")
                    ]}}
                    yield {"model": {"messages": [AIMessage(content="An answer")]}}
            return Agent()

        with (
            patch.object(app, "OpenAIEmbeddings"),
            patch.object(app, "PineconeVectorStore") as store,
            patch.object(app, "init_chat_model"),
            patch.object(app, "create_agent", side_effect=fake_agent),
        ):
            store.return_value.similarity_search.return_value = [doc]
            result = app.run_llm("Question?", "current-source", lambda t, d: events.append(t))
        store.return_value.similarity_search.assert_called_once_with(
            "specific search", k=4, filter={"rag_session": "current-source"}
        )
        self.assertEqual(result["answer"], "An answer")
        self.assertEqual(result["context_docs"][0]["content"], "Evidence")
        self.assertIn("Searching the website", events)

    def test_streamlit_index_and_ask(self):
        ui = AppTest.from_file(str(Path(__file__).with_name("frontend.py"))).run()
        self.assertTrue(ui.text_area[0].disabled)

        def fake_ingestion(url, progress):
            progress("Website ready", "Indexed 2 passages.")
            return {"source_id": "test-source", "url": url, "chunks": 2}

        def fake_answer(question, source_id, progress):
            self.assertEqual((question, source_id), ("What is this?", "test-source"))
            progress("Searching the website", "Retrieval query: What is this?")
            return {
                "answer": "A grounded answer.",
                "context_docs": [{"source": "https://example.com", "content": "Evidence."}],
            }

        with patch.object(ingestion, "load_and_store_documents", side_effect=fake_ingestion):
            ui.text_input[0].set_value("https://example.com")
            ui.button[0].click().run()
        self.assertFalse(ui.exception)
        self.assertFalse(ui.text_area[0].disabled)
        self.assertTrue(any("Website ready" in item.value for item in ui.markdown))

        with patch.object(app, "run_llm", side_effect=fake_answer):
            ui.text_area[0].set_value("What is this?")
            ui.button[1].click().run()
        self.assertFalse(ui.exception)
        self.assertTrue(any("A grounded answer." in item.value for item in ui.markdown))
        self.assertTrue(any("Searching the website" in item.value for item in ui.markdown))
        self.assertEqual(ui.expander[0].label, "Passage 1 · https://example.com")

    def test_streamlit_validation_and_backend_error(self):
        ui = AppTest.from_file(str(Path(__file__).with_name("frontend.py"))).run()
        with patch.object(ingestion, "load_and_store_documents") as load:
            ui.text_input[0].set_value("not-a-url")
            ui.button[0].click().run()
            load.assert_not_called()
        self.assertIn("valid URL", ui.error[0].value)
        with patch.object(ingestion, "load_and_store_documents", side_effect=ValueError("Load failed")):
            ui.text_input[0].set_value("https://example.com")
            ui.button[0].click().run()
        self.assertEqual(ui.error[0].value, "Load failed")
        self.assertTrue(ui.text_area[0].disabled)


if __name__ == "__main__":
    unittest.main()
