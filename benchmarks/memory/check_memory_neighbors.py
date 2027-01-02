"""Reproduce the filtered-HNSW fault in isolated Chroma, without any generative model."""

import argparse
import asyncio
import json
from unittest.mock import patch

from benchmarks.memory import benchmark_memory as memory
from benchmarks.memory.memory_reference import require
from benchmarks.multihop import benchmark_linked_recall as bench
from echomind.memory.episode_fallback import unfilled_neighbors
from echomind.memory.manager import MemoryManager

GRAPH_ERROR = "Cannot return the results in a contigious 2D array. Probably ef or M is too small"


async def measure(*, neural=False, natural=False):
    cases = bench.cases(service=True)
    # Retain unrelated owners and the complete 70-case index. The 30 history questions
    # use the vector path, while explicit linked paths use independent exact lookups.
    start = len(cases) - len(memory.cases())
    require(cases[start:] == memory.cases(), "Unexpected history split")
    counts = dict(questions=0, answerable=0, covered=0, foreign=0, unavailable=0, shortfalls=0)
    if neural:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2 as model

        require(
            (model.DOWNLOAD_PATH / model.EXTRACTED_FOLDER_NAME / "model.onnx").is_file(),
            "MiniLM must already be installed locally",
        )
    with memory.isolated_chroma() as db:
        manager = MemoryManager(chroma=db, memory_links=True, local=not neural)
        collection = manager._episodic
        try:
            if neural:
                memory.configure_encoder(collection)
            await asyncio.to_thread(memory.seed, collection, cases, "linked", subjects=True)
            query = collection.query

            def search(**kwargs):
                if not natural:
                    counts["shortfalls"] += 1
                    raise RuntimeError(GRAPH_ERROR)
                try:
                    return query(**kwargs)
                except RuntimeError as error:
                    if unfilled_neighbors(error):
                        counts["shortfalls"] += 1
                    raise

            with patch.object(collection, "query", side_effect=search) as dense:
                for i, case in enumerate(cases[start:], start):
                    owner = f"linked-{i}"
                    history = await manager._search_episodic(owner, case["question"], links=True)
                    require(
                        dense.call_args.kwargs["where"] == {"user_id": owner},
                        "Missing owner filter",
                    )
                    counts["questions"] += 1
                    counts["answerable"] += bool(case["expected"])
                    counts["unavailable"] += history is None
                    text = "\n".join(history or [])
                    marks = memory.grade(case, "", text)
                    counts["covered"] += marks["covered"]
                    counts["foreign"] += marks["leak"]
                require(dense.call_count == counts["questions"], "Unexpected search count")
            return {
                "injected": not natural,
                "encoder": "MiniLM" if neural else "ngram",
                "records": collection.count(),
                **counts,
            }
        finally:
            await manager.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neural", action="store_true", help="Use the installed MiniLM encoder")
    parser.add_argument(
        "--natural", action="store_true", help="Use real graph queries and count native shortfalls"
    )
    args = parser.parse_args()
    result = asyncio.run(measure(neural=args.neural, natural=args.natural))
    print(json.dumps(result))
    require(
        result["questions"] == 30
        and result["answerable"] == 24
        and result["covered"] == result["answerable"]
        and not result["foreign"]
        and not result["unavailable"],
        "Owner evidence lost in fault injection",
    )
