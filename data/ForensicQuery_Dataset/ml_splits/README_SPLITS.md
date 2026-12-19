# Train / Validation / Test splits

The original case corpus remains shared across all phases because this is a RAG project:
the system must search the same case file when answering train, validation and test questions.

## Files
- `train.json`, `train.jsonl`, `train.csv`: training question-answer examples.
- `validation.json`, `validation.jsonl`, `validation.csv`: validation examples.
- `test.json`, `test.jsonl`, `test.csv`: held-out test examples.
- `split_manifest.json`: split sizes and category distribution.

## Recommended use
1. Index all files under `documents/` and `structured_data/` into your RAG knowledge base.
2. Use `train` examples for optional supervised training or development examples.
3. Use `validation` examples to tune retrieval top-k, chunking, prompts, reranking and abstention thresholds.
4. Freeze the pipeline, then evaluate on `test` exactly once.
5. Score answer correctness, supporting-document recall, citation precision, abstention precision/recall, and unsupported-claim rate.

## Important
This dataset is synthetic and small. The train split is not sufficient to fine-tune an LLM from scratch. It is suitable for prototyping, RAG evaluation, prompt development, and small supervised experiments. For robust model evaluation, expand the number of independently authored cases and questions.

Do not use the test answers as prompt examples or add them to a fine-tuning file.
