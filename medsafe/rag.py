from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from medsafe.corpus import CorpusDoc


@dataclass(frozen=True)
class VectorStoreConfig:
    persist_directory: Path
    collection_name: str = "drug_labels"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"


def build_vectorstore(
    corpus: list[CorpusDoc],
    config: VectorStoreConfig,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> Chroma:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    texts: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for doc in corpus:
        for chunk in splitter.split_text(doc.text):
            texts.append(chunk)
            metadatas.append(doc.metadata)

    embeddings = HuggingFaceEmbeddings(model_name=config.embedding_model_name)

    # If directory already exists, Chroma will reuse it.
    vs = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory=str(config.persist_directory),
        collection_name=config.collection_name,
    )
    return vs


def load_vectorstore(config: VectorStoreConfig) -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=config.embedding_model_name)
    return Chroma(
        persist_directory=str(config.persist_directory),
        collection_name=config.collection_name,
        embedding_function=embeddings,
    )


def llm_backend() -> str:
    if os.getenv("OPENAI_API_KEY"):
        return "openai"

    # Optional: support Ollama if user has it running.
    if os.getenv("OLLAMA_MODEL"):
        return "ollama"

    return "none"
