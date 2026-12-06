"""Strumenti dell'agente Gephid. Tutti offline: nessuno tocca la rete.

- utility (senza conferma): calcolatrice esatta, data/ora, ricerca nei documenti della chat;
- file, SOLO nella cartella di lavoro autorizzata dall'utente: elenca/leggi/cerca senza conferma,
  scrivi con anteprima + conferma;
- codice (sempre con conferma): Python (o Node se installato) dentro `sandbox-exec`, senza rete in
  uscita (solo localhost), scrittura solo in una cartella temporanea, con timeout; i processi lunghi
  (es. un server) restano in background ma possono ascoltare SOLO su 127.0.0.1.

L'output degli strumenti è NON fidato (può contenere prompt injection da file/documenti): per questo
scrittura ed esecuzione restano sempre dietro un clic dell'utente.
"""
import ast, datetime, decimal, glob, math, os, re, shutil, subprocess, tempfile, threading, time, uuid

# ---------------------------------------------------------------- chiamate native del template
# Il modello emette: call:nome{chiave:<|"|>stringa<|"|>,n:3,l:[...],o:{...}}
_Q = '<|"|>'


def parse_call(raw):
    """'call:nome{...}' -> (nome, dict argomenti). ValueError se non è una chiamata valida."""
    raw = (raw or "").strip()
    m = re.match(r"call:([A-Za-z_][\w]*)\s*\{", raw)
    if not m or not raw.endswith("}"):
        raise ValueError("chiamata a strumento non valida")
    p = _ArgParser(raw, m.end() - 1)
    args = p.obj()
    return m.group(1), args


class _ArgParser:
    def __init__(self, s, i):
        self.s, self.i = s, i

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \n\t\r":
            self.i += 1

    def value(self):
        self.ws()
        s, i = self.s, self.i
        if s.startswith(_Q, i):
            j = s.find(_Q, i + len(_Q))
            if j < 0:
                raise ValueError("stringa non chiusa")
            self.i = j + len(_Q)
            return s[i + len(_Q):j]
        if s[i] == "{":
            return self.obj()
        if s[i] == "[":
            self.i += 1; out = []
            self.ws()
            if s[self.i] == "]":
                self.i += 1; return out
            while True:
                out.append(self.value()); self.ws()
                if s[self.i] == ",": self.i += 1; continue
                if s[self.i] == "]": self.i += 1; return out
                raise ValueError("lista malformata")
        m = re.compile(r"[^,}\]]+").match(s, i)
        if not m:
            raise ValueError("valore mancante")
        self.i = m.end()
        tok = m.group(0).strip()
        if tok in ("true", "false"): return tok == "true"
        if tok in ("null", "none", "None"): return None
        try:
            return int(tok)
        except ValueError:
            try: return float(tok)
            except ValueError: return tok

    def obj(self):
        s = self.s
        assert s[self.i] == "{"
        self.i += 1; out = {}
        self.ws()
        if s[self.i] == "}":
            self.i += 1; return out
        while True:
            self.ws()
            m = re.compile(r"[A-Za-z_][\w]*").match(s, self.i)
            if not m:
                raise ValueError("chiave mancante")
            key = m.group(0); self.i = m.end(); self.ws()
            if s[self.i] != ":":
                raise ValueError("':' mancante")
            self.i += 1
            out[key] = self.value(); self.ws()
            if s[self.i] == ",": self.i += 1; continue
            if s[self.i] == "}": self.i += 1; return out
            raise ValueError("oggetto malformato")


# ---------------------------------------------------------------- calcolatrice esatta (niente eval)
_FUNCS = {"sqrt": lambda x: x.sqrt(), "abs": abs, "round": lambda x, n=0: round(x, int(n)),
          "ln": lambda x: x.ln(), "log10": lambda x: x.log10(), "exp": lambda x: x.exp()}
_FLOAT_FUNCS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "log": math.log}
_CONST = {"pi": decimal.Decimal("3.14159265358979323846264338327950288"), "e": decimal.Decimal(1).exp()}


def calc(expr):
    """Valuta un'espressione aritmetica con decimali esatti: 0.1+0.2 = 0.3. ValueError se non ammessa."""
    if len(expr) > 300:
        raise ValueError("espressione troppo lunga")
    try:
        # la virgola è ambigua (decimale italiano o separatore delle migliaia: "1,000"): niente
        # interpretazioni silenziose in uno strumento "esatto", si chiede di usare il punto
        if re.search(r"\d,\d", expr):
            raise ValueError("usa il punto per i decimali e niente separatori delle migliaia (es. 1234.5)")
        tree = ast.parse(expr.replace("^", "**"), mode="eval")
    except SyntaxError:
        raise ValueError("espressione non valida")
    D = decimal.Decimal
    ctx = decimal.Context(prec=28)

    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return D(str(n.value))
        if isinstance(n, ast.Name) and n.id in _CONST: return _CONST[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = ev(n.operand); return v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            op = n.op
            if isinstance(op, ast.Add): return ctx.add(a, b)
            if isinstance(op, ast.Sub): return ctx.subtract(a, b)
            if isinstance(op, ast.Mult): return ctx.multiply(a, b)
            if isinstance(op, ast.Div): return ctx.divide(a, b)
            if isinstance(op, ast.FloorDiv): return ctx.divide_int(a, b)
            if isinstance(op, ast.Mod): return ctx.remainder(a, b)
            if isinstance(op, ast.Pow):
                if abs(b) > 1000 or abs(a) > D(10) ** 100:
                    raise ValueError("potenza troppo grande")
                return ctx.power(a, b)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            args = [ev(x) for x in n.args]
            if n.func.id in _FUNCS: return D(_FUNCS[n.func.id](*args))
            if n.func.id in _FLOAT_FUNCS: return D(repr(_FLOAT_FUNCS[n.func.id](*map(float, args))))
        raise ValueError("operazione non ammessa")

    try:
        v = ev(tree)
    except (decimal.DecimalException, ZeroDivisionError, OverflowError, TypeError) as e:
        raise ValueError("calcolo impossibile: " + type(e).__name__)
    if v == v.to_integral_value() and abs(v) < D(10) ** 28:
        return str(v.quantize(D(1)))
    s = format(v.normalize(ctx), "f")
    return s if len(s) <= 40 else format(v, ".20e")  # numeri enormi: notazione scientifica, niente finta precisione


# ---------------------------------------------------------------- ricerca nei documenti della chat
_WORD = re.compile(r"\w{2,}", re.UNICODE)


def _chunks(text, size=900, overlap=150):
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size]); i += size - overlap
    return out


def _stem(w):
    """Radice grezza per l'italiano: 'parola'/'parole' -> 'parol', 'documento'/'documenti' -> 'document'.
    Senza, la domanda al plurale non trovava il passaggio al singolare (verificato il 6/12/2026)."""
    w = w.lower()
    return w[:-1] if len(w) > 4 and w[-1] in "aeioàèéìòù" else w

def search_docs(docs, query, k=4):
    """BM25 sui pezzi dei documenti allegati alla chat. docs: [{"name","text"}] -> [{"doc","text","score"}]."""
    q = [_stem(w) for w in _WORD.findall(query or "")]
    if not q:
        return []
    pieces = [(d["name"], c) for d in docs for c in _chunks(d.get("text") or "")]
    if not pieces:
        return []
    toks = [[_stem(w) for w in _WORD.findall(c)] for _, c in pieces]
    N = len(pieces); avg = sum(map(len, toks)) / N or 1
    df = {w: sum(1 for t in toks if w in t) for w in set(q)}
    res = []
    for (name, text), t in zip(pieces, toks):
        tf = {}
        for w in t:
            if w in df: tf[w] = tf.get(w, 0) + 1
        sc = sum(math.log(1 + (N - df[w] + .5) / (df[w] + .5)) * tf[w] * 2.2 / (tf[w] + 1.2 * (.25 + .75 * len(t) / avg))
                 for w in tf)
        if sc > 0:
            res.append({"doc": name, "text": text.strip(), "score": round(sc, 2)})
    return sorted(res, key=lambda r: -r["score"])[:k]


# ---------------------------------------------------------------- file dell'utente (con permesso per cartella)
# L'utente dice "guarda la Scrivania": l'agente usa direttamente ~/Desktop e Gephid chiede in chat il
# permesso di leggere QUELLA cartella (sola lettura, finché l'app resta aperta). Mai chiedere di
# andare nelle Impostazioni. Fuori portata, senza nemmeno chiedere: tutto ciò che sta fuori dalla
# home, la home intera, ~/Library e file/cartelle nascosti (.ssh, .config, ...).
FOLDER_ALIASES = {"desktop": "~/Desktop", "scrivania": "~/Desktop", "download": "~/Downloads",
                  "downloads": "~/Downloads", "scaricati": "~/Downloads", "documenti": "~/Documents",
                  "documents": "~/Documents", "immagini": "~/Pictures", "pictures": "~/Pictures",
                  "foto": "~/Pictures"}
FOLDER_NAMES = {"Desktop": "Scrivania", "Downloads": "Download", "Documents": "Documenti", "Pictures": "Immagini"}


def _home():
    return os.path.realpath(os.path.expanduser("~"))


def resolve_user_path(p):
    """Percorso indicato dal modello -> percorso reale dentro la home, o ValueError se fuori portata.
    Accetta "~/Desktop/x", percorsi assoluti, nomi come "Scrivania"/"Download", percorsi relativi alla home."""
    raw = str(p or "").strip().strip('"').strip("'")
    if not raw:
        raise ValueError("Indica quale file o cartella (es. ~/Desktop, ~/Downloads/fattura.pdf).")
    first, _, rest = raw.replace("\\", "/").partition("/")
    if first.lower().strip() in FOLDER_ALIASES:
        raw = FOLDER_ALIASES[first.lower().strip()] + ("/" + rest if rest else "")
    home = _home()
    if raw == "~" or raw.startswith("~/"): raw = home + raw[1:]
    r = os.path.realpath(raw if os.path.isabs(raw) else os.path.join(home, raw))
    if r == home:
        raise ValueError("La home intera è troppo ampia: indica una cartella (Scrivania, Download, Documenti...).")
    if not r.startswith(home + os.sep):
        raise ValueError("Posso guardare solo dentro la tua home (Scrivania, Download, Documenti...).")
    parts = os.path.relpath(r, home).split(os.sep)
    if parts[0] == "Library" or any(x.startswith(".") for x in parts):
        raise ValueError("Questa posizione è riservata (impostazioni, chiavi, posta...): non la guardo.")
    return r


def nice_path(r):
    home = _home()
    return "~" + r[len(home):] if r.startswith(home) else r


def folder_label(folder):
    """'leggere la cartella Scrivania (~/Desktop)' — per la scheda di permesso."""
    base = os.path.basename(folder)
    return f"leggere la cartella {FOLDER_NAMES.get(base, base)} ({nice_path(folder)})"


TEXT_EXT = {".txt", ".md", ".markdown", ".csv", ".json", ".py", ".js", ".ts", ".html", ".css", ".xml", ".yaml",
            ".yml", ".sh", ".go", ".rs", ".java", ".c", ".h", ".cpp", ".log", ".tex", ".ini", ".toml", ".sql"}
MAX_READ = 40000  # caratteri restituiti al modello per un file


class UserFiles:
    """Lettura dei file dell'utente nelle cartelle CONSENTITE (grants: permessi dati in chat per questa
    sessione + l'eventuale cartella sempre consentita delle Impostazioni). Scrittura: solo file nuovi."""

    def __init__(self, extract, grants):
        self.extract = extract  # (nome, bytes) -> testo: riusa l'estrazione PDF/Word/Excel del backend
        self.grants = grants    # insieme di cartelle (percorsi reali) già consentite

    def is_allowed(self, r):
        return any(r == g or r.startswith(g + os.sep) for g in self.grants)

    @staticmethod
    def folder_of(r):
        return r if os.path.isdir(r) else os.path.dirname(r)

    def need_grant(self, path):
        """None se si può leggere subito, altrimenti la cartella da chiedere all'utente."""
        r = resolve_user_path(path)
        return None if self.is_allowed(r) else self.folder_of(r)

    def _check(self, path):
        r = resolve_user_path(path)
        if not self.is_allowed(r):
            raise ValueError("Permesso di lettura non concesso per " + nice_path(self.folder_of(r)))
        return r

    def list_files(self, folder):
        base = self._check(folder)
        if not os.path.isdir(base):
            raise ValueError("Cartella inesistente: " + nice_path(base))
        out, names = [], sorted(n for n in os.listdir(base) if not n.startswith("."))
        for n in names[:300]:
            full = os.path.join(base, n)
            try: self._check(full)
            except ValueError: continue  # symlink che porta fuori portata: non mostrarlo
            if os.path.isdir(full): out.append(n + "/")
            else: out.append(f"{n}  ({os.path.getsize(full)} B)")
        head = f"{nice_path(base)}: {len(names)} elementi" + (" (mostrati i primi 300)" if len(names) > 300 else "")
        return head + "\n" + ("\n".join(out) or "(cartella vuota)")

    def read_file(self, path, max_chars=None):
        p = self._check(path)
        if not os.path.isfile(p):
            raise ValueError("File inesistente: " + nice_path(p))
        if os.path.getsize(p) > 80 * 1024 * 1024:
            raise ValueError("File troppo grande.")
        with open(p, "rb") as f:
            text = self.extract(os.path.basename(p), f.read())
        lim = max_chars or MAX_READ
        if len(text) > lim:
            # Avviso esplicito: con il solo "[troncato]" il modello inventava i dati che stavano
            # nella parte non mostrata (verificato il 6/12/2026: un codice a metà file -> "7391").
            return (text[:lim] + f"\n\n[ATTENZIONE: file TRONCATO. Mostrati i primi {lim} caratteri su {len(text)}: "
                    "il resto NON è qui sopra. Per trovare un'informazione nel resto del file usa cerca_nei_file "
                    "sulla sua cartella; non inventare quello che non vedi.]")
        return text

    def grep(self, query, folder):
        base = self._check(folder)
        q = (query or "").lower()
        if not q:
            raise ValueError("Testo da cercare mancante.")
        hits, seen = [], 0
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__")]
            for n in files:
                if os.path.splitext(n)[1].lower() not in TEXT_EXT: continue
                seen += 1
                if seen > 2000: break
                full = os.path.join(dirpath, n)
                try:
                    self._check(full)  # un symlink che porta fuori: salta
                    if os.path.getsize(full) > 2 * 1024 * 1024: continue
                    with open(full, encoding="utf-8", errors="ignore") as f:
                        for ln, line in enumerate(f, 1):
                            if q in line.lower():
                                hits.append(f"{nice_path(full)}:{ln}: {line.strip()[:200]}")
                                if len(hits) >= 60: return "\n".join(hits) + "\n[... altri risultati omessi]"
                except (OSError, ValueError):
                    continue
        return "\n".join(hits) or "Nessun risultato."

    @staticmethod
    def new_target(path):
        """L'agente crea SOLO file nuovi: mai modificare, sovrascrivere o cancellare quelli dell'utente."""
        p = resolve_user_path(path)
        if os.path.lexists(p):
            raise ValueError(f"{nice_path(p)} esiste già: posso solo creare file nuovi, scegli un altro nome.")
        if not os.path.isdir(os.path.dirname(p)):
            raise ValueError("Cartella inesistente: " + nice_path(os.path.dirname(p)))
        return p

    def write_preview(self, path, content):
        p = self.new_target(path)
        shown = content[:20000]
        rest = len(content) - len(shown)
        return (f"{nice_path(p)} · {len(content.encode())} B · nuovo file\n\n" + shown +
                (f"\n[... altri {rest} caratteri non mostrati]" if rest else ""))

    def write_file(self, path, content):
        p = self.new_target(path)
        if p.lower().endswith(".docx"):
            _write_docx(p, content)
        else:
            with open(p, "x", encoding="utf-8") as f:  # "x": fallisce se nel frattempo il file è comparso
                f.write(content)
        return f"File creato: {nice_path(p)} ({os.path.getsize(p)} B)."


def _write_docx(path, md):
    """Markdown essenziale -> Word: titoli (#), elenchi (-, *, 1.), paragrafi, **grassetto**."""
    import docx
    d = docx.Document()
    for block in re.split(r"\n\s*\n", md.strip()):
        for line in block.splitlines():
            line = line.rstrip()
            if not line: continue
            h = re.match(r"(#{1,4})\s+(.*)", line)
            if h:
                d.add_heading(h.group(2).strip(), level=len(h.group(1))); continue
            b = re.match(r"\s*([-*•]|\d+[.)])\s+(.*)", line)
            par = d.add_paragraph(style=("List Number" if b and b.group(1)[0].isdigit() else "List Bullet") if b else None)
            text = b.group(2) if b else line
            for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
                if part: par.add_run(part).bold = bool(i % 2)
    d.save(path)


# ---------------------------------------------------------------- codice in sandbox
PROCS = {}       # id -> {"proc", "cmd", "dir", "started", "log"}
_PROCS_LOCK = threading.Lock()
RUN_TIMEOUT = 30
MAX_CODE = 20000  # oltre, l'utente non può davvero rivedere il codice prima di approvarlo


def _node_bin():
    cands = [shutil.which("node"), "/opt/homebrew/bin/node", "/usr/local/bin/node", os.path.expanduser("~/.volta/bin/node")]
    cands += sorted(glob.glob(os.path.expanduser("~/.nvm/versions/node/*/bin/node")), reverse=True)
    cands += sorted(glob.glob(os.path.expanduser("~/.local/share/fnm/node-versions/*/installation/bin/node")), reverse=True)
    cands += sorted(glob.glob(os.path.expanduser("~/Library/Application Support/fnm/node-versions/*/installation/bin/node")), reverse=True)
    return next((c for c in cands if c and os.path.isfile(c) and os.access(c, os.X_OK)), None)


# Segreti che il codice non deve poter leggere (la lettura del resto serve: Python/Node vivono anche in home).
_NO_READ = ["~/.ssh", "~/.aws", "~/.gnupg", "~/.config/diffuchat", "~/Library/Keychains", "~/Library/Cookies",
            "~/Library/Application Support/Gephid", "~/Library/Mail", "~/Library/Messages"]


def _profile(workdir, exec_root, readable=()):
    """Profilo sandbox-exec. Verificato dal vivo (2026-10-04):
    - NESSUNA connessione in uscita, nemmeno verso localhost: la regola "localhost:*" lasciava raggiungere
      il backend di Gephid (127.0.0.1:8890, da cui si può scrivere ovunque nella home) e una deny sulla
      sola porta 8890 NON ha effetto. Un server avviato qui dentro resta raggiungibile dall'esterno
      (le connessioni in ingresso non sono "outbound").
    - DNS (dnssd), LaunchServices (`open`) e Apple Events negati: niente uscite laterali.
    - scrittura solo nella cartella del lavoro; niente lettura dei segreti in _NO_READ.
    - LETTURA nella home solo dove serve (6/12/2026): l'interprete, la cartella del lavoro e le
      cartelle consentite in chat (`readable`). Prima valeva `(allow default)` con la sola lista
      _NO_READ, e il codice approvato poteva leggere ~/.zsh_history, ~/.netrc, i token di HF o
      cartelle mai consentite e riportarne il contenuto in chat. I metadati (stat) restano
      leggibili: servono a risolvere i percorsi dell'interprete.
    - si può eseguire SOLO l'interprete (la sua installazione, exec_root): niente rm, sh, osascript,
      curl... nemmeno tramite subprocess/os.system; e niente segnali ad altri processi.
    - niente fork (6/12/2026): un fork bomb nel codice approvato saturava i processi dell'utente per
      37 minuti (l'uccisione del gruppo allo scadere non ferma una catena di fork già partita). I
      thread restano permessi; multiprocessing no, come già subprocess.
    NB: il bind su 0.0.0.0 NON è bloccabile da qui: lo intercetta il controllo con lsof."""
    q = lambda p: os.path.realpath(os.path.expanduser(p)).replace('"', "")
    no_read = " ".join(f'(subpath "{q(p)}")' for p in _NO_READ)
    ok_read = " ".join(f'(subpath "{q(p)}")' for p in [workdir, *exec_root.split("\n"), *readable] if p)
    return f"""(version 1)
(allow default)
(deny network-outbound)
(deny process-fork)
(deny process-exec)
(allow process-exec {" ".join(f'(subpath "{q(r)}")' for r in exec_root.split(chr(10)))})
(deny signal)
(allow signal (target self))
(deny mach-lookup (global-name "com.apple.dnssd.service") (global-name "com.apple.coreservices.launchservicesd") (global-name-prefix "com.apple.lsd"))
(deny appleevent-send)
(deny file-write*)
(allow file-write* (subpath "{q(workdir)}") (subpath "/dev"))
(deny file-read-data (subpath "{q("~")}"))
(allow file-read-data {ok_read})
(deny file-read* {no_read})
"""


def _listen_addrs(pid):
    """Indirizzi su cui il processo E I SUOI FIGLI (stesso gruppo) sono in ascolto TCP, via lsof."""
    try:
        out = subprocess.run(["lsof", "-nP", "-a", "-iTCP", "-sTCP:LISTEN", "-g", str(pid), "-F", "n"],
                             capture_output=True, text=True, timeout=4).stdout
    except Exception:
        return []
    return sorted({ln[1:] for ln in out.splitlines() if ln.startswith("n")})  # es. "127.0.0.1:8097", "*:8098"


def _loopback_only(addrs):
    return all(a.startswith("127.") or a.startswith("[::1]") or a.startswith("localhost") for a in addrs)


def run_code(lang, code, timeout=RUN_TIMEOUT, background=False, readable=()):
    """Esegue codice in sandbox. -> {"output","exit","timeout"} oppure, in background,
    {"id","running","output"}. Un processo in background che ascolta oltre 127.0.0.1 viene fermato."""
    lang = (lang or "python").lower()
    work = tempfile.mkdtemp(prefix="gephid-run-")
    if lang in ("python", "py", "python3"):
        import sys
        src = os.path.join(work, "main.py"); cmd = [sys.executable, "-u", src]
        # l'installazione di Python e, se è un venv, anche il venv (pyvenv.cfg, site-packages)
        exec_root = "\n".join(sorted({os.path.realpath(sys.base_prefix), os.path.realpath(sys.prefix)}))
    elif lang in ("node", "javascript", "js"):
        node = _node_bin()
        if not node:
            return {"output": "Node.js non è installato su questo Mac: posso usare Python.", "exit": 127, "timeout": False}
        src = os.path.join(work, "main.js"); cmd = [node, src]
        exec_root = os.path.dirname(os.path.dirname(os.path.realpath(node)))
    else:
        return {"output": f"Linguaggio non supportato: {lang} (solo python o node).", "exit": 2, "timeout": False}
    with open(src, "w", encoding="utf-8") as f:
        f.write(code)
    prof = os.path.join(work, ".sandbox.sb")
    with open(prof, "w") as f:
        f.write(_profile(work, exec_root, readable))
    env = {"PATH": "/usr/bin:/bin", "HOME": work, "TMPDIR": work, "PYTHONDONTWRITEBYTECODE": "1", "LANG": "en_US.UTF-8"}
    full = ["/usr/bin/sandbox-exec", "-f", prof] + cmd
    # Gruppo di processi proprio (pgid = pid): Stop/timeout uccidono anche i figli, e lsof -g li vede.
    # Se il backend muore di SIGKILL questi sopravvivrebbero: li ripulisce cleanup_orphans() all'avvio
    # del backend e il launcher (pkill su "gephid-run-", il prefisso della loro cartella).
    if not background:
        p = subprocess.Popen(full, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, start_new_session=True)
        flag = {}
        _mem_guard(p, flag)
        try:
            out, _ = p.communicate(timeout=timeout)
            if flag.get("mem"):
                return {"output": ((out or "")[-4000:] + f"\n[fermato: oltre {RUN_MEM_MAX >> 30} GiB di memoria]").strip(),
                        "exit": -9, "timeout": False, "memory": True}
            return {"output": (out or "").strip()[-8000:] or "(nessun output)", "exit": p.returncode, "timeout": False}
        except subprocess.TimeoutExpired:
            _killpg(p)
            out, _ = p.communicate()
            return {"output": ((out or "")[-4000:] + f"\n[interrotto dopo {timeout}s]").strip(), "exit": -9, "timeout": True}
        finally:
            _killpg(p)  # eventuali figli rimasti (es. un fork in background) non sopravvivono
            shutil.rmtree(work, ignore_errors=True)
    log = os.path.join(work, ".out.log")
    lf = open(log, "w")
    p = subprocess.Popen(full, cwd=work, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    _mem_guard(p, {})
    pid = uuid.uuid4().hex[:8]
    with _PROCS_LOCK:
        PROCS[pid] = {"proc": p, "cmd": lang, "dir": work, "started": time.time(), "log": log, "lf": lf}
    time.sleep(1.5)  # tempo di avviarsi (e di mettersi in ascolto, se è un server)
    addrs = _listen_addrs(p.pid) if p.poll() is None else []
    if addrs and not _loopback_only(addrs):
        stop_proc(pid)
        return {"id": pid, "running": False, "output": "Fermato: era in ascolto su " + ", ".join(addrs) +
                ". Per sicurezza Gephid consente solo server su 127.0.0.1 (localhost)."}
    return {"id": pid, "running": p.poll() is None, "listen": addrs, "output": proc_output(pid)}


def proc_output(pid, tail=4000):
    e = PROCS.get(pid)
    if not e: return ""
    try:
        with open(e["log"], encoding="utf-8", errors="ignore") as f:
            return f.read()[-tail:]
    except OSError:
        return ""


RUN_MEM_MAX = 4 << 30  # impronta massima del codice in sandbox (pagine compresse incluse)

def _footprint(pid):
    """phys_footprint del processo (byte) via libproc, senza lanciare programmi; None se non leggibile."""
    try:
        import ctypes
        lib = _footprint.lib = getattr(_footprint, "lib", None) or ctypes.CDLL("/usr/lib/libproc.dylib")
        buf = (ctypes.c_uint64 * 12)()  # rusage_info_v0: uuid[16] + 10 contatori a 64 bit
        if lib.proc_pid_rusage(int(pid), 0, ctypes.byref(buf)) != 0:
            return None
        return int(buf[2 + 7])  # uuid occupa 2 slot; ri_phys_footprint è l'8° contatore
    except Exception:
        return None

def _mem_guard(p, flag, limit=None):
    """Thread: ferma il processo se la sua memoria supera il tetto. Un programma che alloca e
    scrive decine di GB metterebbe in crisi il Mac (e il modello di Gephid che gira accanto)."""
    limit = limit or RUN_MEM_MAX
    def loop():
        while p.poll() is None:
            fp = _footprint(p.pid)
            if fp and fp > limit:
                flag["mem"] = fp; _killpg(p); return
            time.sleep(0.05)  # una syscall: a ~10 GB/s di scrittura si sfora al massimo di ~0,5 GB
    threading.Thread(target=loop, daemon=True, name="gephid-memguard").start()

def _killpg(p):
    try: os.killpg(p.pid, 9)
    except Exception: pass


def stop_proc(pid):
    with _PROCS_LOCK:
        e = PROCS.pop(pid, None)
    if not e: return False
    _killpg(e["proc"])
    try: e["proc"].wait(timeout=3)
    except Exception: pass
    try: e["lf"].close()
    except Exception: pass
    shutil.rmtree(e["dir"], ignore_errors=True)
    return True


def cleanup_orphans():
    """All'avvio del backend: processi dell'agente sopravvissuti a un backend ucciso (SIGKILL)."""
    try: subprocess.run(["pkill", "-9", "-f", "gephid-run-"], timeout=4, capture_output=True)
    except Exception: pass


def procs_status():
    out = []
    for pid, e in list(PROCS.items()):
        if e["proc"].poll() is not None:  # terminato: libera cartella e file di log
            stop_proc(pid); continue
        addrs = _listen_addrs(e["proc"].pid)  # un server può mettersi in ascolto DOPO il controllo iniziale
        if addrs and not _loopback_only(addrs):
            stop_proc(pid); continue
        out.append({"id": pid, "lang": e["cmd"], "running": True, "secs": int(time.time() - e["started"]), "listen": addrs})
    return out


def stop_all():
    for pid in list(PROCS):
        stop_proc(pid)


# ---------------------------------------------------------------- schemi per il template
def _fn(name, desc, props=None, required=None):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props or {}, "required": required or []}}}


S = {"type": "string"}
TOOLS_BASE = [
    _fn("calcola", "Calcola un'espressione aritmetica in modo esatto (+ - * / // % **, sqrt, ln, log10, sin, cos, pi). Usalo per OGNI conto.",
        {"espressione": S}, ["espressione"]),
    _fn("data_ora", "Restituisce data e ora attuali del computer."),
    _fn("cerca_nei_documenti", "Cerca nei documenti allegati alla chat i passaggi più pertinenti a una domanda (utile per documenti lunghi).",
        {"query": S}, ["query"]),
    _fn("esegui_codice", "Esegue un breve programma Python o Node in una sandbox senza rete, che non può lanciare altri "
        "programmi né toccare i file dell'utente: solo calcoli e piccole prove. L'utente deve approvare. "
        "Usa in_background=true solo per processi che restano attivi (es. un server su 127.0.0.1).",
        {"linguaggio": {"type": "string", "enum": ["python", "node"]}, "codice": S, "in_background": {"type": "boolean"}},
        ["linguaggio", "codice"]),
]
_P = {"type": "string", "description": "percorso, es. ~/Desktop, ~/Downloads/fattura.pdf, ~/Documents/note.md"}
TOOLS_FILES = [
    _fn("elenca_file", "Elenca file e sottocartelle di una cartella dell'utente (es. ~/Desktop). La prima volta "
        "Gephid chiede all'utente il permesso di leggere quella cartella.", {"cartella": _P}, ["cartella"]),
    _fn("leggi_file", "Legge un file dell'utente (testo, PDF, Word, Excel), es. ~/Downloads/contratto.pdf.",
        {"path": _P}, ["path"]),
    _fn("cerca_nei_file", "Cerca un testo nei file di testo di una cartella dell'utente.", {"testo": S, "cartella": _P},
        ["testo", "cartella"]),
    _fn("scrivi_file", "Crea un NUOVO file (md, txt, csv, json, docx...) in una cartella dell'utente. Non può modificare, "
        "sovrascrivere né cancellare file esistenti. L'utente deve approvare.",
        {"path": _P, "contenuto": S}, ["path", "contenuto"]),
]
CONFIRM = {"scrivi_file", "esegui_codice"}


def schemas():
    return TOOLS_BASE + TOOLS_FILES


def now_text():
    d = datetime.datetime.now()
    giorni = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
    return f"{giorni[d.weekday()]} {d.strftime('%d/%m/%Y %H:%M')}"
