import re

class METext:
    def __init__(self, raw_text: str):
        self.raw_text = raw_text
        self.cleaned_text = None
        self.tokens = None
        self.ngrams = None

    def clean(self):
        text = self.raw_text.lower()

        # Replace line breaks with spaces
        text = text.replace("\n", " ")

        # Remove folio references
        text = re.sub(r'on leaf\d+(?:,\w+)?', '', text)

        # Remove bracketed editorial notes
        text = re.sub(r'\[.*?\]', '', text)

        # Remove section headers like "§ 1. ..."
        text = re.sub(r'§\s*\d+.*?\.', '', text)

        # Remove editorial page headers like "PAGE 12"
        text = re.sub(r"\bPAGE\s*\d+\b", "", text)

        # Remove editorial heading "description"
        text = re.sub(r"\bdescription\b", "", text)

        # Remove odd separators
        text = text.replace("//", " ")

        # Replace editorial line markers with spaces
        text = text.replace("/", " ")

        # Remove pilcrow symbols but preserve word boundaries
        text = text.replace("¶", " ")

        # Remove punctuation
        text = re.sub(r"[^\w\s]", "", text)

        # Collapse multiple spaces
        text = re.sub(r"\s+", " ", text)

        self.cleaned_text = text.strip()

        return self.cleaned_text

    def tokenize(self):
        if self.cleaned_text is None:
            self.clean()

        self.tokens = self.cleaned_text.split()

        return self.tokens

    def ngramize(self, n_values=(3, 4)):
        if self.tokens is None:
            self.tokenize()

        self.ngrams = {}

        for token in self.tokens:

            padded = f" {token} "

            token_ngrams = []

            for n in n_values:

                for i in range(len(padded) - n + 1):
                    token_ngrams.append(
                        padded[i:i+n]
                    )

            self.ngrams[token] = token_ngrams

        return self.ngrams
