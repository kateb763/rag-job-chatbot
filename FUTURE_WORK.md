# Future Work

This document outlines improvements I would make to this RAG pipeline given more time.

## Evaluation with RAGAS

Currently the pipeline is validated manually using boundary test questions (e.g. asking for salary information that isn't in the dataset and verifying the model responds with "Not mentioned in any of the job postings"). While this confirms basic correctness, it doesn't objectively measure quality at scale.

The next step would be to implement formal evaluation using RAGAS. This would include steps such as:

- Building a labeled test set of 20-30 question/answer pairs grounded in the dataset
- Scoring the pipeline on three key metrics:
  - **Faithfulness** — does the answer only use information from retrieved context?
  - **Answer Relevancy** — does the answer actually address the question?
  - **Context Precision** — are the retrieved chunks relevant to the question?

This would replace eyeballing with a repeatable, quantitative benchmark that could be run after any change to chunking strategy, prompt, or retrieval settings.
