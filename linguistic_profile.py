import joblib
from collections import defaultdict, Counter


class LinguisticProfile:

    def __init__(self, tokens):

        self.tokens = tokens

        self.inverse_lookup = joblib.load(
            "models/inverse_lookup.joblib"
        )

        self.matched_features = defaultdict(Counter)

        self.total_tokens = 0
        self.matched_tokens = 0
        self.coverage = 0

    def extract_features(self):

        self.total_tokens = len(self.tokens)

        for token in self.tokens:

            if token in self.inverse_lookup:

                self.matched_tokens += 1

                questionnaire_ids = self.inverse_lookup[token]

                for item in questionnaire_ids:
                    questionnaire_id = item["id"]
                    self.matched_features[questionnaire_id][token] += 1

        if self.total_tokens > 0:
            self.coverage = (
                self.matched_tokens / self.total_tokens
            ) * 100

    def coverage_report(self):

        return {
            "Total tokens": self.total_tokens,
            "Matched tokens": self.matched_tokens,
            "Unmatched tokens": self.total_tokens - self.matched_tokens,
            "Coverage (%)": round(self.coverage, 2),
            "Questionnaire items matched": len(self.matched_features)
        }
