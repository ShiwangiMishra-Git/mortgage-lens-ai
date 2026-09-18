"""Lazy, environment-configured model and policy retrieval dependencies."""
import os
import re
from functools import lru_cache
from threading import Lock
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
_store_lock = Lock()
_store = None


def require_configuration():
    if not os.environ.get('OPENAI_API_KEY', '').strip():
        raise ValueError('Set OPENAI_API_KEY in the same Terminal before starting the app, or in Hugging Face Space secrets. Restart the app after changing settings.')


@lru_cache(maxsize=1)
def get_model():
    require_configuration()
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.getenv('OPENAI_MODEL', 'gpt-4o-mini'), temperature=0,
        api_key=os.environ['OPENAI_API_KEY'],
        base_url=os.getenv('OPENAI_BASE_URL') or os.getenv('OPENAI_API_BASE') or None,
        timeout=60, max_retries=1,
    )


def get_policy_store():
    """Build one process-local index lazily; never ship a stale notebook index."""
    global _store
    with _store_lock:
        if _store is None:
            require_configuration()
            from langchain_openai import OpenAIEmbeddings
            from langchain_community.vectorstores import Chroma
            from langchain_community.document_loaders import PyPDFLoader
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            documents = PyPDFLoader(str(DATA_DIR / 'underwriting_policies.pdf')).load()
            chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(documents)
            embeddings = OpenAIEmbeddings(
                model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'),
                api_key=os.environ['OPENAI_API_KEY'],
                base_url=os.getenv('OPENAI_BASE_URL') or os.getenv('OPENAI_API_BASE') or None,
                request_timeout=60, max_retries=1,
            )
            _store = Chroma.from_documents(chunks, embeddings, collection_name='project3_policy')
        return _store


def retrieve_relevant_policies(query, vectorstore):
    sections = {}
    for doc in vectorstore.similarity_search(query, k=6):
        text = doc.page_content.strip()
        match = re.match(r'^\d+\.\d+\s+[A-Za-z ].+', text)
        section = match.group(0) if match else 'OTHER'
        if text not in sections.setdefault(section, []):
            sections[section].append(text)
    return '\n\n'.join('\n'.join(parts) for parts in sections.values())


def check_connection():
    """Explicit user-triggered probes; each makes a small billable API request."""
    from .errors import describe_error
    try:
        require_configuration()
    except ValueError as error:
        return str(error)
    results = []
    try:
        get_model().invoke('Reply with OK.')
        results.append('Chat model: connected.')
    except Exception as error:
        results.append('Chat model: ' + describe_error(error))
    try:
        from langchain_openai import OpenAIEmbeddings
        embeddings = OpenAIEmbeddings(
            model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'),
            api_key=os.environ['OPENAI_API_KEY'],
            base_url=os.getenv('OPENAI_BASE_URL') or os.getenv('OPENAI_API_BASE') or None,
            request_timeout=30, max_retries=0,
        )
        embeddings.embed_query('Connection test')
        results.append('Embedding model: connected.')
    except Exception as error:
        results.append('Embedding model: ' + describe_error(error))
    return '\n\n'.join(results)
