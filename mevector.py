import joblib

class MEVector:

    def __init__(self, text, vectorizer):
        self.text = text
        self.vectorizer = vectorizer
        self.vector = None

    def transform(self):
        self.vector = self.vectorizer.transform(
            [self.text.cleaned_text]
        )

        return self.vector
