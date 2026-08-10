from evaluation.cleaning import pipeline_for_corpus
from evaluation.evaluation import evaluate_texts

texts = pipeline_for_corpus(
    ""
)

results = evaluate_texts(texts)

print(results)

results.to_csv(
    "results/evaluation_results.csv",
    index=False
)
