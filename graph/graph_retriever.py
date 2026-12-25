from logger import logger

class GraphRetriever:
    def __init__(self, graph):
        self.graph = graph

    def retrieve(self, vector_results, max_neighbors=3):
        contexts = []
        seen = set()
        for result in vector_results:
            metadata = result["metadata"]
            chunk_id = metadata.get("node_id")
            if not chunk_id or chunk_id not in self.graph:
                continue
            node = self.graph.nodes[chunk_id]
            context = {
                "text": node.get("text", ""),
                "document": node.get("document", ""),
                "page": node.get("page", ""),
                "similarity": result["score"],
                "related_categories": []
            }
            for neighbor in list(self.graph.neighbors(chunk_id))[:max_neighbors]:
                neighbor_data = self.graph.nodes[neighbor]
                if neighbor_data.get("type") == "category":
                    category = neighbor_data.get("name")
                    if category and category not in context["related_categories"]:
                        context["related_categories"].append(category)
            key = context["text"]
            if key not in seen:
                contexts.append(context)
                seen.add(key)
        logger.info("Graph context retrieved", extra={"event": "graph_context_retrieved", "data": {"contexts": len(contexts)}})
        return contexts