import re

class METext:
    def __init__(self, raw_text, cleaned_text, tokens):
        self.raw_text = raw_text
        self.cleaned_text = None
        self.tokens = None

    def clean(self):
        text = self.raw_text.lower()

        # Replace line breaks with spaces
        text = text.replace("\n", " ")

        # Remove punctuation
        text = re.sub(r"[^\w\s]", "", text)

        # Remove folio references
        text = re.sub(r'on leaf\d+(?:,\w+)?', '', text)

        # Remove bracketed editorial notes
        text = re.sub(r'\[.*?\]', '', text)

        # Remove section headers like "§ 1. ..."
        text = re.sub(r'§\s*\d+.*?\.', '', text)

        # Remove odd separators
        text = text.replace("//", " ")

        # Replace editorial line markers with spaces
        text = text.replace("/", " ")

        # Remove pilcrow symbols but preserve word boundaries
        text = text.replace("¶", " ")

        # Collapse multiple spaces
        text = re.sub(r"\s+", " ", text)

        self.cleaned_text = text.strip()

        return self.cleaned_text
