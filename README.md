# Website intelligence workspace

The `src/rag-2` workspace indexes a public webpage and lets you ask questions
about it. The activity panel shows loading, indexing, retrieval, and answer
generation steps; retrieved passages are available beneath each answer.

1. Install the project dependencies with `uv sync` and configure `OPENAI_API_KEY` and
   `PINECONE_API_KEY` in your environment or a `.env` file.
2. Create a Pinecone index named `rag-project` with 1536 dimensions and cosine
   similarity. The existing `src/rag-2/create-index.py` script **deletes and
   recreates** that index, so use it only if its existing data can be removed.
3. From the repository root, run:

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run src\rag-2\frontend.py --server.address 127.0.0.1
   ```

4. Open the local URL printed by Streamlit (normally http://127.0.0.1:8501),
   add a URL, and ask a question once indexing finishes.

The server runs locally. Page content is sent to OpenAI and Pinecone for
embedding, retrieval, and answering; only add content you are authorized to
share with those services. Each ingestion is isolated for retrieval, but its
vectors remain in Pinecone after the app stops. A page refresh or server
restart requires adding the website again.