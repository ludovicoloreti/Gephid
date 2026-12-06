"""Coda del worker: il timeout di blocco vale solo per i job già partiti."""
import queue, threading, time
import diffuchat as D


def _worker_in_thread(monkeypatch):
    jobs = queue.Queue()
    monkeypatch.setattr(D, "JOBS", jobs)
    t = threading.Thread(target=D._model_worker, daemon=True)
    t.start()
    return jobs


def test_job_in_coda_non_scatta_il_timeout(monkeypatch):
    _worker_in_thread(monkeypatch)
    monkeypatch.setattr(D, "JOB_EVENT_TIMEOUT", 0.2)
    monkeypatch.setattr(D, "IS_BUNDLED", False)
    lungo = D.Job(lambda job: time.sleep(0.9))  # più lungo del timeout, ma vivo
    threading.Thread(target=D.stream_job, args=(lungo, lambda e: True), daemon=True).start()
    time.sleep(0.05)
    eventi = []
    def emit(e):
        eventi.append(e); return True
    breve = D.Job(lambda job: job.q.put(("delta", "ciao")))
    D.stream_job(breve, emit)
    assert {"delta": "ciao"} in eventi
    assert not any("error" in e for e in eventi)


def test_job_in_coda_annullato_se_il_client_sparisce(monkeypatch):
    _worker_in_thread(monkeypatch)
    monkeypatch.setattr(D, "JOB_EVENT_TIMEOUT", 0.1)
    monkeypatch.setattr(D, "IS_BUNDLED", False)
    lungo = D.Job(lambda job: time.sleep(0.5))
    threading.Thread(target=D.stream_job, args=(lungo, lambda e: True), daemon=True).start()
    time.sleep(0.05)
    eseguito = []
    sparito = D.Job(lambda job: eseguito.append(1))
    D.stream_job(sparito, lambda e: False)  # il primo keep-alive fallisce
    time.sleep(0.7)
    assert sparito.cancel.is_set() and not eseguito


def test_run_on_worker_aspetta_in_coda(monkeypatch):
    _worker_in_thread(monkeypatch)
    monkeypatch.setattr(D, "JOB_EVENT_TIMEOUT", 0.2)
    D.JOBS.put(D.Job(lambda job: time.sleep(0.8)))
    time.sleep(0.05)
    assert D.run_on_worker(lambda status: "fatto") == "fatto"
