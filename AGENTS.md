# Project instructions

- Follow the latest D4 Design Specification for architecture, contracts, source rights and Configurations A–D. Current implementation scope is D5 Configuration A only.
- Use BGE-M3 dense embeddings, ChromaDB cosine retrieval, and DeepSeek Flash for generation. Preserve source provenance and the fixed `ukm_public` boundary of `/ask`.
- Treat ingestion as an offline operation. Publish only validated complete index snapshots. Do not send private, unapproved, or interview corpus content to DeepSeek.
- Keep UI copy in English and support Auto, English and Bahasa Melayu answer languages.
- Keep the code straightforward. Document any parameters that need a pilot and state actual test results.
- Do not commit or push without the owner's explicit approval. Exclude credentials, raw/restricted data, model weights, local databases and caches from Git.
