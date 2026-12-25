import json
import re
from pathlib import Path
import pymupdf
import networkx as nx
from config import LEGAL_CORPUS_DIR, GRAPH_FILE, CHUNK_SIZE, CHUNK_OVERLAP, ONTOLOGY_FILE
from logger import logger

def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks

def load_categories():
    with open(ONTOLOGY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)["categories"]

def extract_pdf_chunks(pdf_path):
    doc = pymupdf.open(pdf_path)
    chunks = []
    for page_number in range(len(doc)):
        page = doc.load_page(page_number)
        text = clean_text(page.get_text())
        if not text:
            continue
        for chunk_number, chunk in enumerate(chunk_text(text)):
            chunks.append({
                "text": chunk,
                "document": pdf_path.name,
                "page": page_number,
                "chunk": chunk_number
            })
    return chunks

def find_related_categories(text, categories):
    text_lower = text.lower()
    matches = []
    for category in categories:
        words = [word.lower() for word in re.findall(r"[A-Za-z]+", category["name"]) if len(word) > 3]
        if words and any(word in text_lower for word in words):
            matches.append(category["name"])
    return matches

def build_graph():
    graph = nx.Graph()
    categories = load_categories()
    legal_files = list(Path(LEGAL_CORPUS_DIR).glob("*.pdf"))
    logger.info("Building legal graph", extra={"event": "graph_build_start", "data": {"files": len(legal_files)}})
    total_chunks = 0
    for pdf_path in legal_files:
        document_id = f"doc::{pdf_path.stem}"
        graph.add_node(document_id, type="document", name=pdf_path.name)
        chunks = extract_pdf_chunks(pdf_path)
        previous_chunk = None
        for item in chunks:
            chunk_id = f"{document_id}::page::{item['page']}::chunk::{item['chunk']}"
            graph.add_node(chunk_id, type="legal_chunk", text=item["text"], document=item["document"], page=item["page"])
            graph.add_edge(document_id, chunk_id, relation="contains")
            if previous_chunk:
                graph.add_edge(previous_chunk, chunk_id, relation="next_chunk")
            for category in find_related_categories(item["text"], categories):
                category_id = f"category::{category}"
                graph.add_node(category_id, type="category", name=category)
                graph.add_edge(chunk_id, category_id, relation="related_to")
            previous_chunk = chunk_id
            total_chunks += 1
    nx.node_link_data(graph)
    with open(GRAPH_FILE, "w", encoding="utf-8") as f:
        json.dump(nx.node_link_data(graph), f, ensure_ascii=False)
    logger.info("Legal graph built", extra={"event": "graph_build_complete", "data": {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(), "chunks": total_chunks}})
    return graph

def load_graph():
    with open(GRAPH_FILE, "r", encoding="utf-8") as f:
        return nx.node_link_graph(json.load(f))