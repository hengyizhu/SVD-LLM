import re


def ptb_detokenizer(doc):
    return doc["sentence"]


def process_results(doc, results):
    (loglikelihood,) = results
    text = doc["sentence"]
    words = len(re.split(r"\s+", text))
    bytes_ = len(text.encode("utf-8"))
    return {
        "word_perplexity": (loglikelihood, words),
        "byte_perplexity": (loglikelihood, bytes_),
        "bits_per_byte": (loglikelihood, bytes_),
    }

