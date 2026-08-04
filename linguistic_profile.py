import joblib
from collections import Counter


class LinguisticProfile:

    def __init__(self, tokens):

        self.tokens = tokens

        self.inverse_lookup = joblib.load(
            "models/inverse_lookup.joblib"
        )

        self.matched_features = Counter()


    def extract_features(self):

        for token in self.tokens:

            if token in self.inverse_lookup:

                questionnaire_id = self.inverse_lookup[token]

                self.matched_features[questionnaire_id] += 1

        return self.matched_features
