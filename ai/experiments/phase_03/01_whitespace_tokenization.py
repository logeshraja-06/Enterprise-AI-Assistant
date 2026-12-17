"""
Experiment 01: Basic Whitespace Tokenization (and Why It Differs From Model Tokenization)

Purpose:
    Demonstrate naive whitespace splitting vs. character/word counts and show why
    real AI models cannot rely on `text.split()`.
Input:
    A sample Nexora policy sentence with punctuation, currency, and policy ID.
Parameter effects:
    Changing `.split()` vs `.split(" ")` changes how consecutive spaces or newlines behave.
Common mistakes:
    Assuming `len(text.split())` equals model token count (punctuation stays attached
    to words, and long or rare words are never split into subwords).
"""

# Step 1: Define a sample policy sentence
sample_text = "POL-HR-001 (v2.1): Employees must NOT exceed $50.00/day."

# Step 2: Split on arbitrary whitespace runs
whitespace_tokens = sample_text.split()

# Step 3: Compare counts
print("Input:", sample_text)
print("Character count:", len(sample_text))
print("Whitespace token count:", len(whitespace_tokens))
print("Whitespace tokens:", whitespace_tokens)

