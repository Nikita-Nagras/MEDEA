import joblib

class MEVector:

    def __init__(self, text, vectorizer_path):
        self.text = text
        self.vectorizer_path = vectorizer_path
        self.vector = None

    def transform(self):
        self.vector = self.vectorizer.transform(
            [self.text.cleaned_text]
        )

        return self.vector

    
