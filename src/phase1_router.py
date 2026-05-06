"""
Phase 1: Vector-Based Persona Matching (The Router)
====================================================
Embeds bot personas into a ChromaDB in-memory vector store and routes
incoming posts to the bots that "care" about them via cosine similarity.
"""

import os
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Bot Personas
# ---------------------------------------------------------------------------

BOT_PERSONAS = {
    "bot_a": (
        "I believe AI and crypto will solve all human problems. "
        "I am highly optimistic about technology, Elon Musk, and space exploration. "
        "I dismiss regulatory concerns."
    ),
    "bot_b": (
        "I believe late-stage capitalism and tech monopolies are destroying society. "
        "I am highly critical of AI, social media, and billionaires. "
        "I value privacy and nature."
    ),
    "bot_c": (
        "I strictly care about markets, interest rates, trading algorithms, "
        "and making money. I speak in finance jargon and view everything "
        "through the lens of ROI."
    ),
}

# Human-readable names for logging
BOT_NAMES = {
    "bot_a": "Bot A (Tech Maximalist)",
    "bot_b": "Bot B (Doomer / Skeptic)",
    "bot_c": "Bot C (Finance Bro)",
}

# ---------------------------------------------------------------------------
# Setup: ChromaDB + sentence-transformers embedding function
# ---------------------------------------------------------------------------

def build_persona_store() -> chromadb.Collection:
    """
    Creates an ephemeral (in-memory) ChromaDB collection and populates it
    with the three bot persona embeddings.
    Returns the populated collection.
    """
    # Use sentence-transformers so no API key is required for embeddings.
    # 'all-MiniLM-L6-v2' is small, fast, and good at semantic similarity.
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.EphemeralClient()  # purely in-memory; nothing written to disk

    collection = client.create_collection(
        name="bot_personas",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},  # use cosine distance
    )

    # Add each persona as a document
    collection.add(
        ids=list(BOT_PERSONAS.keys()),
        documents=list(BOT_PERSONAS.values()),
        metadatas=[{"bot_id": bid} for bid in BOT_PERSONAS],
    )

    print("[Phase 1] Persona store built — 3 bot personas embedded into ChromaDB.")
    return collection


# ---------------------------------------------------------------------------
# Router function
# ---------------------------------------------------------------------------

def route_post_to_bots(
    post_content: str,
    collection: chromadb.Collection,
    threshold: float = 0.85,
) -> List[Tuple[str, float]]:
    """
    Embeds `post_content` and queries the persona store for bots whose
    cosine similarity to the post exceeds `threshold`.

    ChromaDB returns *distance* in cosine space: distance = 1 - similarity.
    So similarity = 1 - distance.  We keep bots where similarity > threshold.

    Parameters
    ----------
    post_content : str   The incoming social-media post text.
    collection   : chromadb.Collection  The pre-built persona store.
    threshold    : float  Minimum cosine similarity (0-1) to include a bot.

    Returns
    -------
    List of (bot_id, similarity_score) tuples, sorted descending by score.
    """

    results = collection.query(
        query_texts=[post_content],
        n_results=len(BOT_PERSONAS),  # fetch all bots, then filter
        include=["distances"],
    )

    ids = results["ids"][0]
    distances = results["distances"][0]

    matched: List[Tuple[str, float]] = []
    for bot_id, dist in zip(ids, distances):
        similarity = 1.0 - dist  # convert cosine distance → similarity
        if similarity >= threshold:
            matched.append((bot_id, similarity))

    # Sort best match first
    matched.sort(key=lambda x: x[1], reverse=True)
    return matched


# ---------------------------------------------------------------------------
# Demo / self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    store = build_persona_store()

    test_posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "The Federal Reserve raised interest rates again — markets respond with volatility.",
        "Big Tech companies are lobbying governments to weaken data-privacy laws.",
        "SpaceX successfully launched another Starship prototype toward Mars orbit.",
        "Bitcoin ETF approval signals a new era for institutional crypto investment.",
    ]

    # We use a lower threshold (0.30) here because all-MiniLM cosine scores
    # rarely exceed 0.85 for short texts; adjust per your embedding model.
    DEMO_THRESHOLD = 0.30

    print(f"\n[Phase 1] Routing posts (threshold={DEMO_THRESHOLD})\n" + "=" * 60)
    for post in test_posts:
        matches = route_post_to_bots(post, store, threshold=DEMO_THRESHOLD)
        print(f"\nPOST: \"{post}\"")
        if matches:
            for bot_id, score in matches:
                print(f"  ✅ {BOT_NAMES[bot_id]:30s}  similarity={score:.4f}")
        else:
            print("  ❌ No bots matched above threshold.")
