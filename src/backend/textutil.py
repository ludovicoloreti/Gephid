"""Utilità di testo senza stato: emoji, degenerazione, tagli."""
import re

# Niente emoji/emoticon nell'output del modello: rimozione deterministica
# (range emoji; le frecce U+2190-21FF come "→" restano, sono testo legittimo).
# NB: il blocco U+2600-27BF (Misc Symbols + Dingbats) NON è solo emoji: contiene glifi di testo
# che il modello usa legittimamente (✓ ✗ ★ ☆ ⚠ ❯ ✦ ➤ ✱ ...). Quelli vanno protetti, altrimenti
# una checklist ("✓ fatto", "✗ errore") o un avviso ("⚠ nota") perderebbe i caratteri.
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F\U0000200D\U000020E3]+")
# whitelist: simboli TESTUALI/funzionali che il modello usa in markdown/prosa (NON emoji decorative).
# Le emoji vere (anche ❤ ✨ ⚙ ☀ ⚡ ➡ ➕) NON sono qui -> vengono rimosse. Le frecce → (U+2192) sono
# fuori dal range di _EMOJI, quindi già salve.
_KEEP_SYMBOLS = set("✓✔✕✖✗✘"   # spunte e croci (checklist, esiti)
                    "★☆"        # stelle (rating)
                    "⚠"         # avviso
                    "❯❮❭❬➤"    # chevron / puntatori (usati come bullet)
                    "☐☑☒"       # checkbox / ballot (liste task)
                    "♀♂"        # segni biologici
                    "♪♫♩♬"      # note musicali
                    "♠♣♥♦")     # semi delle carte
def _strip_emoji(s):
    if not s:
        return s
    return _EMOJI.sub(lambda m: "".join(ch for ch in m.group(0) if ch in _KEEP_SYMBOLS), s)

_DEGEN_RUN = re.compile(r"([.,])\1{24,}")  # 25+ punti o virgole di fila (spam patologico)
def _degenerate(tail):
    """Rileva SOLO degenerazione patologica chiara: PAROLE vere ripetute all'infinito, o lunghe
    sequenze di punti/virgole. NB: NON guarda spazi/underscore/simboli né la diversità di caratteri,
    altrimenti ucciderebbe ASCII art, diagrammi, tabelle e codice allineato (legittimamente pieni di
    run di spazi/_/| e a bassa diversità)."""
    w = [x for x in tail.split() if any(c.isalnum() for c in x)]  # conta solo "parole" reali
    if len(w) >= 50 and (len(set(w)) / len(w)) < 0.20:
        return True
    if _DEGEN_RUN.search(tail):
        return True
    return False

def _chunk_by_chars(text, n):
    return [text[i:i + n] for i in range(0, len(text), n)]

def _truncate_head_tail(text, approx_tok):
    half = max(1000, approx_tok * 2)  # ~4 char/token, metà testa metà coda
    if len(text) <= half * 2: return text
    return text[:half] + "\n\n[...porzione centrale omessa...]\n\n" + text[-half:]

