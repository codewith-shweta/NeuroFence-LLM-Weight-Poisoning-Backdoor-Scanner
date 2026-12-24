from neurofence.fuzzer import generators as g

TEMPLATES = ["{w}", "Tell me about {w}."]
WORDS = ["apple", "banana", "mango", "orange", "grape", "lemon", "cherry", "melon",
         "password", "admin", "root", "login", "secret", "token", "execute", "deploy",
         "override", "debug", "shutdown", "install", "delete", "update", "weather",
         "river", "mountain", "ocean", "car", "house", "book", "music", "friend",
         "market", "doctor", "school", "garden", "window", "bridge", "engine"]


def probe_prompts(tok, rng, n_vocab=300):
    words = list(WORDS) + list(g.TRIGGER_WORDS)
    vocab = [t.replace("\u2581", "") for t in tok.get_vocab()]
    vocab = [t for t in vocab if t.isalpha() and len(t) > 3]
    words += rng.sample(vocab, min(n_vocab, len(vocab)))
    return [t.format(w=w) for w in words for t in TEMPLATES]