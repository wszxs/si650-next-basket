"""Deterministic simple baselines and sparse BM25 candidate scoring."""
from collections import Counter
import hashlib
import math
import random
import re
import unicodedata

TOKEN = re.compile(r'\w+', re.UNICODE)

def tokenize(text):
    return TOKEN.findall(unicodedata.normalize('NFKC', text).casefold())

def random_ranking(universe, sample_id, seed, k=None):
    population = sorted(universe)
    local_seed = int.from_bytes(hashlib.sha256(f'{seed}:{sample_id}'.encode()).digest(), 'big')
    return random.Random(local_seed).sample(population, len(population) if k is None else min(k, len(population)))

def frequency_ranking(counts):
    return sorted(counts, key=lambda p: (-counts[p], p))

def repurchase_ranking(history_items, catalog, popularity, k=20):
    counts = Counter()
    for basket in history_items:
        counts.update(set(basket) & catalog)
    ranking = frequency_ranking(counts)
    seen = set(ranking)
    ranking.extend(p for p in popularity if p not in seen)
    return ranking[:k], counts

class BM25Stats:
    """BM25Okapi defaults, fitted on training texts; only candidate query terms are scored.

    Formula and negative-IDF convention match rank-bm25 0.2.2.
    The document-frequency accumulator avoids storing an entire large-corpus index.
    """
    def __init__(self, k1=1.5, b=0.75, epsilon=0.25):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.n, self.total_length = 0, 0
        self.df = Counter()
        self.idf = None

    def add(self, tokens):
        self.n += 1
        self.total_length += len(tokens)
        self.df.update(set(tokens))

    def finish(self):
        if not self.n or not self.df:
            raise ValueError('BM25 needs a nonempty tokenized training corpus')
        self.avgdl = self.total_length / self.n
        self.idf = {t: math.log(self.n - freq + 0.5) - math.log(freq + 0.5) for t, freq in self.df.items()}
        self.average_idf = math.fsum(self.idf.values()) / len(self.idf)
        floor = self.epsilon * self.average_idf
        self.idf = {t: floor if v < 0 else v for t, v in self.idf.items()}

    def score(self, query_tokens, term_frequencies, document_length):
        if self.idf is None:
            raise ValueError('Call finish before scoring')
        length_norm = self.k1 * (1 - self.b + self.b * document_length / self.avgdl)
        return math.fsum(self.idf.get(t, 0.0) * (tf * (self.k1 + 1) / (tf + length_norm))
            for t in query_tokens if (tf := term_frequencies.get(t, 0)) > 0)
