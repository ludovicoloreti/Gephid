"""Funzioni pure del backend. Importare diffuchat importa mlx_vlm (venv di sviluppo) ma NON carica il
modello: load_model() parte solo da __main__."""
import os
import pytest
import diffuchat as D


def test_validate_config_limiti_e_tipi():
    c = D.validate_config({"default_steps": 3, "default_max_tokens": "x", "port": 80, "ocr_engine": "boh",
                           "system_prompt": "a" * 5000, "model": "  m/x  "})
    assert c["default_steps"] == D.STEP_MIN
    assert c["default_max_tokens"] == D.DEFAULTS["default_max_tokens"]
    assert c["port"] == 1024  # niente porte privilegiate: clamp al minimo
    assert c["ocr_engine"] == D.DEFAULTS["ocr_engine"]
    assert len(c["system_prompt"]) == 2000 and c["model"] == "m/x"


def test_strip_emoji_tiene_i_simboli_testuali():
    assert D._strip_emoji("ok ✓ fatto 🎉 ⚠ nota ✨") == "ok ✓ fatto  ⚠ nota "


def test_degenerate_solo_ripetizioni_patologiche():
    assert D._degenerate("ciao " * 60)
    assert D._degenerate("." * 30)
    assert not D._degenerate("| a | b |\n|---|---|\n" * 20 + "     ____")
    assert not D._degenerate(" ".join(f"parola{i}" for i in range(80)))


def test_system_message_prefisso_con_documenti(monkeypatch):
    monkeypatch.setitem(D.CFG, "system_prompt", "Regole.")
    m = D.system_message("===== DOCUMENTO: a.txt =====\nZAFFIRO")
    assert m["role"] == "system" and m["content"].startswith("Regole.") and "ZAFFIRO" in m["content"]
    monkeypatch.setitem(D.CFG, "system_prompt", "")
    assert D.system_message("") is None


def test_clean_toglie_marcatori_dalle_risposte_vecchie():
    out = D._clean([{"role": "assistant", "content": "<|channel>thought\n<channel|>Ciao"},
                    {"role": "system", "content": "x"}, {"role": "user", "content": 3}])
    assert out == [{"role": "assistant", "content": "Ciao"}]


def test_safe_save_target(tmp_path):
    home = tmp_path / "home"; (home / "doc").mkdir(parents=True)
    ok, err = D.safe_save_target(str(home / "doc" / "a.md"), str(home))
    assert err is None and ok.endswith("a.md")
    assert D.safe_save_target(str(home / ".." / "x.md"), str(home))[1]           # fuori dalla home
    assert D.safe_save_target(str(home), str(home))[1]                             # la home stessa
    assert D.safe_save_target(str(home / "manca" / "a.md"), str(home))[1]          # cartella inesistente
    os.symlink("/tmp", home / "link")
    assert D.safe_save_target(str(home / "link" / "a.md"), str(home))[1]           # symlink che esce


def test_touch_ingest_lru_protegge_la_chat_in_corso(monkeypatch):
    monkeypatch.setattr(D, "INGEST", {}); monkeypatch.setattr(D, "INGEST_MAX", 3)
    for i in "abcd": D.INGEST[i] = {"kind": "doc"}
    D._touch_ingest(["a"])      # "a" è della chat in corso: usato di recente
    D._evict_ingest()
    assert "a" in D.INGEST and "b" not in D.INGEST


def test_generation_fallback_preserves_image_and_decoding_options(monkeypatch):
    from mlx_vlm.generate import dispatch, diffusion

    monkeypatch.setattr(diffusion, "is_diffusion_model", lambda model: True)
    def incompatible(*args):
        raise TypeError("changed private API")
    monkeypatch.setattr(dispatch, "_prepare_generation_inputs", incompatible)
    received = {}
    def fallback(model, processor, **kwargs):
        received.update(kwargs)
        yield "chunk"
    monkeypatch.setattr(D, "stream_generate", fallback)
    chunks = []
    D._run_generation("prompt", {"image": ["image.png"], "skip_special_tokens": True, "max_tokens": 128}, chunks.append)
    assert received == {"prompt": "prompt", "image": ["image.png"], "skip_special_tokens": True, "max_tokens": 128}
    assert chunks == ["chunk"]


def test_api_private_di_mlx_vlm_usate_per_lo_streaming():
    """_run_generation usa due funzioni private di mlx-vlm: se cambiano, lo streaming
    torna a blocchi interi senza errori. Questo test lo fa notare al prossimo bump."""
    import inspect
    from mlx_vlm.generate import dispatch
    from mlx_vlm.generate.diffusion import stream_diffusion_generate_from_kwargs
    assert list(inspect.signature(dispatch._prepare_generation_inputs).parameters) == [
        "model", "processor", "prompt", "image", "audio", "video", "kwargs"]
    p = inspect.signature(stream_diffusion_generate_from_kwargs).parameters
    assert "on_result" in p and "skip_special_tokens" in p


def test_continuazione_col_ragionamento_chiude_il_canale():
    assert D._cont_prefix(True) == "<|channel>thought\n<channel|>"
    assert D._cont_prefix(False) == ""  # spento: lo fa già il template


def test_run_generation_non_perde_le_opzioni(monkeypatch):
    """mlx-vlm 0.8.x: _prepare_generation_inputs restituisce solo i dati del processore e aggiorna
    sul posto il dict delle opzioni. Gephid usava il valore restituito e perdeva max_tokens & co."""
    from mlx_vlm.generate import dispatch, diffusion
    def finta_prepare(model, processor, prompt, image, audio, video, kwargs):
        kwargs.update({"mm_token_type_ids": None})
        return "ids", None, "mask", {"mm_token_type_ids": None}
    visti = {}
    def finta_sdg(model, proc, tok, ids, pv, mask, sids, kw, **k):
        visti.update(kw); return iter(())
    monkeypatch.setattr(dispatch, "_prepare_generation_inputs", finta_prepare)
    monkeypatch.setattr(diffusion, "stream_diffusion_generate_from_kwargs", finta_sdg)
    monkeypatch.setattr(diffusion, "is_diffusion_model", lambda m: True)
    D._run_generation("prompt", {"max_tokens": 77, "max_denoising_steps": 9, "prefill_step_size": 2048}, lambda c: True)
    assert visti.get("max_tokens") == 77 and visti.get("max_denoising_steps") == 9
    assert visti.get("prefill_step_size") == 2048


def test_attesa_permesso_macos_non_blocca_il_worker(monkeypatch):
    """Dentro la .app open() resta bloccata finché l'utente non risponde al permesso di macOS:
    si aspetta con un avviso e, senza risposta, si restituisce un errore chiaro."""
    import threading, time
    monkeypatch.setattr(D, "OS_PERMISSION_WAIT", 1)
    job = D.Job(lambda j: None)
    r = D._with_os_permission(job, lambda: time.sleep(5) or "letto", "~/Documents")
    assert r.startswith("Errore: macOS non ha dato")
    stati = []
    while not job.q.empty(): stati.append(job.q.get())
    assert any("macOS chiede il permesso" in (e[1] or "") for e in stati if e[0] == "status")
    def negato(): raise PermissionError("no")
    assert "Privacy e sicurezza" in D._with_os_permission(D.Job(lambda j: None), negato, "~/Desktop")
    assert D._with_os_permission(D.Job(lambda j: None), lambda: "ok", "~/x") == "ok"
