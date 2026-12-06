"""Modelli su disco e download da HuggingFace. La rete si usa SOLO qui, su azione esplicita
dell'utente (primo download, "Cerca aggiornamenti"): mai un controllo automatico."""
import os, threading

def list_local_models():
    """Elenca i modelli a DIFFUSIONE già presenti sul Mac (gli unici che Gephid può usare):
    cache HuggingFace + LM Studio. Filtra fuori Qwen/Gemma/Whisper ecc. (incompatibili)."""
    out, seen = [], set()
    def is_diff(s): return "diffusion" in s.lower()
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    if os.path.isdir(hub):
        for d in sorted(os.listdir(hub)):
            if not d.startswith("models--"): continue
            snap = os.path.join(hub, d, "snapshots")
            if not (os.path.isdir(snap) and os.listdir(snap)): continue  # scaricato davvero
            hid = d[len("models--"):].replace("--", "/")
            if is_diff(hid) and hid not in seen:
                seen.add(hid); out.append({"id": hid, "label": hid})
    lms = os.path.expanduser("~/.lmstudio/models")
    if os.path.isdir(lms):
        for pub in sorted(os.listdir(lms)):
            pp = os.path.join(lms, pub)
            if not os.path.isdir(pp): continue
            for repo in sorted(os.listdir(pp)):
                p = os.path.join(pp, repo)
                if not is_diff(repo): continue
                try: files = os.listdir(p)
                except Exception: continue
                if any(f.endswith(".safetensors") for f in files):
                    out.append({"id": p, "label": pub + "/" + repo + "  (LM Studio)"})
    return out


# ---------- Downloader del modello ----------
_DL = {"got": 0, "total": 0, "active": False, "cancel": False}
_DL_LOCK = threading.Lock()  # rende atomico il check-and-set del download

import contextlib
@contextlib.contextmanager
def _online():
    """Sospende la modalità offline per il tempo strettamente necessario, poi la ripristina
    SEMPRE (anche su eccezione). huggingface_hub legge sia l'env sia la costante già importata."""
    os.environ["HF_HUB_OFFLINE"] = "0"; os.environ["TRANSFORMERS_OFFLINE"] = "0"
    try:
        from huggingface_hub import constants as _hc; _hc.HF_HUB_OFFLINE = False
    except Exception: pass
    try:
        yield
    finally:
        os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            from huggingface_hub import constants as _hc2; _hc2.HF_HUB_OFFLINE = True
        except Exception: pass

def _hf_cache_dir(repo):
    try:
        from huggingface_hub.constants import HF_HUB_CACHE as _C
    except Exception:
        _C = os.path.expanduser("~/.cache/huggingface/hub")
    return os.path.join(_C, "models--" + repo.replace("/", "--"))

def local_revision(repo):
    """sha della revisione in cache (refs/main), o None se il modello non viene dall'hub
    (cartella locale: lì non esiste il concetto di aggiornamento)."""
    if os.path.isdir(os.path.expanduser(repo)):
        return None
    try:
        with open(os.path.join(_hf_cache_dir(repo), "refs", "main")) as f:
            return f.read().strip() or None
    except Exception:
        return None

def _sibling_oid(s):
    """oid del file = nome del blob nella cache HF (sha256 per LFS, git blob sha altrimenti)."""
    lfs = getattr(s, "lfs", None)
    if isinstance(lfs, dict): oid = lfs.get("sha256")
    else: oid = getattr(lfs, "sha256", None)
    return oid or getattr(s, "blob_id", None)

def _missing_files(repo, siblings):
    """File del repo NON già presenti nel blob-store della cache. La cache HF indirizza per hash:
    se il blob c'è (anche da un'altra revisione), quel file non va riscaricato. È il motivo per cui
    un aggiornamento del solo chat_template costa KB e non l'intero modello."""
    blobs = os.path.join(_hf_cache_dir(repo), "blobs")
    out = []
    for s in (siblings or []):
        oid = _sibling_oid(s)
        if not oid or not os.path.exists(os.path.join(blobs, oid)):
            out.append({"path": getattr(s, "rfilename", "?"), "size": getattr(s, "size", 0) or 0})
    return out

def model_update_info(repo):
    """Confronta la revisione locale con quella su HuggingFace e dice cosa cambierebbe DAVVERO.
    Chiamata solo da POST /api/model/check, cioè solo se l'utente preme il pulsante."""
    if os.path.isdir(os.path.expanduser(repo)):
        return {"supported": False, "reason": "Il modello è una cartella locale: non ha aggiornamenti."}
    from huggingface_hub import HfApi
    with _online():
        info = HfApi().model_info(repo, files_metadata=True)
    files = _missing_files(repo, info.siblings)
    cur = local_revision(repo)
    return {"supported": True, "current": cur, "latest": info.sha,
            "up_to_date": bool(cur) and cur == info.sha and not files,
            "files": files[:20], "n_files": len(files),
            "bytes": sum(f["size"] for f in files)}

def model_cached(repo):
    """True se il modello è già su disco (cartella locale o cache HF completa)."""
    try:
        if os.path.isdir(os.path.expanduser(repo)):
            return any(f.endswith(".safetensors") for f in os.listdir(os.path.expanduser(repo)))
        from huggingface_hub import snapshot_download
        snapshot_download(repo, local_files_only=True)
        return True
    except Exception:
        return False

def download_model_stream(emit, repo):
    """Scarica `repo` da HuggingFace con progresso (GB/%/velocità). Pausa via _DL['cancel'].
    Serve sia il primo download sia gli aggiornamenti: snapshot_download prende solo i file
    mancanti, e il totale è calcolato sul DELTA (non sui 28GB del repo), così la percentuale è
    veritiera anche quando si aggiorna un solo file o si riprende un download interrotto."""
    import threading, time as _t
    from huggingface_hub import snapshot_download, HfApi
    from huggingface_hub.utils import tqdm as _hf_tqdm
    with _online():
        try:
            info = HfApi().model_info(repo, files_metadata=True)
            total = sum(f["size"] for f in _missing_files(repo, info.siblings))
        except Exception:
            total = 0
    _DL.update(got=0, total=total, active=True, cancel=False)
    class _P(_hf_tqdm):
        def update(self, n=1):
            # somma solo le barre in byte (download file), non quella conta-file
            if getattr(self, "unit", "") in ("B", "iB") or (getattr(self, "total", 0) or 0) > 100000:
                _DL["got"] += n
            if _DL["cancel"]: raise KeyboardInterrupt("paused")
            return super().update(n)
    stop = threading.Event()
    def pump():
        last = (_DL["got"], _t.time())
        while not stop.is_set():
            _t.sleep(0.5)
            now = _t.time(); g = _DL["got"]; tot = _DL["total"] or 1
            speed = (g - last[0]) / max(1e-6, now - last[1]); last = (g, now)
            emit({"gotGB": round(g / 1e9, 1), "totalGB": round(tot / 1e9, 1),
                  "pct": min(100, int(g / tot * 100)), "speed": round(speed / 1e6, 1)})
    th = threading.Thread(target=pump, daemon=True); th.start()
    try:
        with _online():   # ripristina l'offline anche se snapshot_download esplode
            snapshot_download(repo, tqdm_class=_P)
        emit({"downloaded": True})
    except KeyboardInterrupt:
        emit({"paused": True, "gotGB": round(_DL["got"] / 1e9, 1)})
    except Exception as e:
        emit({"error": str(e)[:200]})
    finally:
        stop.set(); _DL["active"] = False

