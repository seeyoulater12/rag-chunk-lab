# Why chunking matters

Retrieval augmented generation grounds a language model in your own documents.
The retriever can only return what the chunker produced. Chunks that are too
large dilute relevance with unrelated text. Chunks that are too small lose the
context needed to answer.

Sentence aware splitting keeps passages coherent. Overlap carries context
across chunk boundaries so an answer split between two chunks is still found.
Tune size and overlap against your embedding model and your questions.
