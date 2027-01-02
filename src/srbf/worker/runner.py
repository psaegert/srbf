"""The srbf worker runner: runs a model-side worker script inside ITS OWN interpreter and speaks
the srbf worker protocol over a local socket.

Standard library only, executed by path (``<python> runner.py --connect 127.0.0.1:PORT <worker.py>``
or ``... --module some.module``): the model's environment needs neither srbf nor any of its
dependencies. The protocol travels over the socket srbf listens on; the worker's stdin, stdout
and stderr stay plain streams (srbf captures them into its log), so a runtime that seizes or
closes them, as Julia does under PySR, cannot touch the protocol.

Protocol, one JSON object per line (``NaN``/``Infinity`` allowed: both ends are Python)::

    -> {"type": "init", "options": {...}, "warmup": false, "stored": false, "card_memory_gib": 24.0}
    <- {"type": "ready", "python": "...", "version": "3.x.y", "worker": "...", "info": {...},
        "load_time": 0.5, "setup_time": 2.1 | null, "worker_sha256": "..." | null,
        "packages": {"numpy": "2.1.0", ...} | null, "packages_error": "..." (only when listing failed),
        "predicts_stored": true}                     (whether the worker defines "stored")
    -> {"type": "fit", "id": 7, "x": [[...], ...], "y": [...], "x_val": [[...], ...],
        "variables": ["x1", ...], "meta": {...},
        "predict": "all" | "answer" | "none", "predict_limit": 60.0}
    <- {"type": "result", "id": 7, "expression": "...", "fit_time": 1.23,
        "y_pred": [...] | null, "y_pred_val": [...] | null, "constants": [...] | null,
        "candidates": ["...", ...] | null, "candidates_dropped": 0, "candidate_values": [[...] | null, ...] | null,
        "extra": {...}, "error": null | "...",
        "exit_code": -9 (only when a process the fit ran in died),
        "to_follow": [null, 0, 1, ...] (only when the worker returned "predict": the formulas whose values follow, null
        for the answer and the position of a candidate in "candidates")}
    <- {"type": "prediction", "id": 7, "candidate": null | 0, "fit": "<base64>" | null, "val": "<base64>" | null,
        "error": null | "...", "lost": false}      (one for each entry of "to_follow", in this order; the values on "x"
                                     and on "x_val", one little-endian float64 per point)
    -> {"type": "stored", "id": 8, "forms": ["...", ...], "x": [[...], ...], "x_val": [[...], ...]}
                                     (only after an "init" with "stored": true; one "prediction" follows for each form)
    -> {"type": "close"}
    <- {"type": "closed"}

Worker contract -- a Python file (or module) defining:

``fit(x, y, *, x_val, variables, meta, options, state) -> dict``
    Required. ``x`` is a list of rows (one list of floats per support point), ``y`` the targets,
    ``x_val`` the validation rows (possibly empty), ``variables`` the column names of ``x`` in
    order: the returned expression must use exactly these names. Returns a dict with at least
    ``"expression"``, an infix string in plain arithmetic notation (``2*x1 + x2**3``, function
    calls for unary operators) with numeric constants, in the operator vocabulary of the SimpliPy
    engine the run is judged with (``srbf_worker_helpers.respell_legacy_prefix`` converts the
    pre-0.12 vocabulary). Optional keys: ``y_pred`` and ``y_pred_val`` (the model's own
    predictions for the answer, for a worker without ``predict``), ``constants``,
    ``fit_time`` (seconds, until the method holds its answer and candidates; writing them as text is not part
    of it; measured around the call when absent), ``extra`` (a JSON-serializable
    dict merged into the result record), ``error`` (a message; the sample counts as failed; the failure is the
    method's: an ``error_class`` in the dict is not read), and with it ``exit_code``, for a worker that runs its fit
    in a process of its own and finds it dead without an answer: that process's exit code as ``multiprocessing`` and
    ``subprocess`` give it, negative for a signal (srbf then records what the system says about the death, as it does
    for the worker itself). A worker whose method answered but whose answer it cannot
    write down raises ``srbf_worker_helpers.Unwritable`` (with the fit's time and ``extra``): the runner records that
    failure as srbf's (``error_class: "infra"``).
    ``"candidates"``: every expression the method ends with, a list of infix strings like
    ``expression`` (each with its fitted constants written in): a method that keeps a hall of fame
    returns its hall of fame (both, if it keeps two such sets, as DSO keeps its front); one without returns the final pool it picks its answer from (its
    front, its final population, the samples or beams it fitted); a method that ends with one
    model returns none. srbf judges and stores every candidate and the expression with them; ``expression``
    stays the answer. A method that ends with candidates and no rule of its own for picking one
    returns ``"candidates"`` without ``"expression"``; srbf then picks one only if the config sets
    ``selection``, and records the problem as failed otherwise. Every candidate is kept, whatever
    the number or length; an entry that is ``None`` (no string for that candidate) is counted in
    ``candidates_dropped``. ``"candidate_extras"``: what the method knows about each candidate, a dict
    from a name to a list with one JSON value per entry of ``candidates`` (``{"log_prob": [...],
    "multiplicity": [...]}``); srbf stores them with the candidates, as they are. What the method
    knows about the problem as a whole (counts of invalid or unconverged candidates) goes in
    ``extra``.
    ``"candidate_values"``: the method's own values of every candidate on ``x`` (a list per entry of ``candidates``, None
    for one it has no values for), from a worker that names no answer and has them when its fit ends: srbf picks the answer
    by them. A method that computes them for this alone does so within its ``fit_time``.
    ``"predict"``: the method's own prediction, a function ``predict(candidate, x)`` that gives one number for each row of
    ``x``. ``candidate`` is a position in ``candidates``, or None for ``expression``. **srbf scores what it gives**, for the
    answer and for every candidate, and stores the FVU of the written formula beside it. The runner calls it on ``x`` and on
    ``x_val`` once the whole answer has been sent, so it is part of no time: first for the answer, then for every candidate
    that is not None and not the answer itself. A call that raises, or that gives something else than one number per row,
    fails that formula and no other. Where it raises because a process of the worker's own ended in it, the exception says so
    in ``exit_code`` (``srbf_worker_helpers.PredictorDied``), and srbf records the death. So does one that ends the process or does not return within ``predict_limit`` seconds,
    but the candidates behind it then have no process to answer for them, and srbf counts them as lost, as it does where the
    function raises an exception with a true attribute ``lost`` (``srbf_worker_helpers.PredictorGone``). A worker whose
    method can end the process sets ``"predict_in_fork": True`` where a copy of it (``os.fork``) can predict: the calls are
    then made in a copy, and a new copy goes on behind a formula that ended the last one. Without ``predict`` the answer is
    scored by ``y_pred`` and ``y_pred_val``, if they are there, and every other candidate by the values of its text.
``load(options) -> state``
    Optional. Called once after ``init`` with the config's ``options``; the returned object is
    passed to every ``fit`` as ``state``.
``setup(state, options) -> state | None``
    Optional. Data-independent preparation after ``load``: compiling, warming up on a problem of
    the worker's own. It runs before the clock starts, in every worker process srbf starts (after
    every restart too). A returned object other than None replaces ``state``. Written as
    ``setup(state, options, *, warmup)``, it is told whether srbf's warm-up problem follows
    (``init``'s ``warmup``), so that it can leave a throwaway fit of its own to that problem.
    A worker that makes one says how it went in ``info`` under ``throwaway_fit_error`` (None, or
    why it failed); srbf records it with the worker's start and warns about a failure.
``info(state) -> dict``
    Optional. Versions and provenance for the ``ready`` message.
``stored(options) -> function``
    Optional, for a run whose candidates are judged after it (``srbf rejudge``). It returns a function that turns the
    ``form`` of a stored candidate into the method's own prediction with it, ``predict(x)``: one number for each row of
    ``x``. The worker hands the forms over as ``candidate_extras["form"]``, one JSON value per candidate: the formula in the
    words of the method's own package. srbf calls ``stored`` in a process of its own, in place of ``load`` and ``setup``, so
    it loads what a formula needs and no more.

``ready`` reports the seconds ``load`` and ``setup`` took (``setup_time`` is null without a
``setup``); srbf records them in the run's metadata, never in a fit time. srbf's own warm-up
problem, when the run asks for one, arrives as an ordinary ``fit`` whose ``meta`` says
``"warmup": true``; its answer is discarded.
"""
import array
import base64
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import select
import signal
import socket
import sys
import time
import traceback
import warnings

#: The seconds a formula has for its values where the request names no limit.
PREDICT_LIMIT_S = 60.0

USAGE = ("usage: python runner.py --connect HOST:PORT <worker.py>\n"
         "       python runner.py --connect HOST:PORT --module <importable.module>")


def limit_card_memory(gib):
    """PyTorch gives this process no more than ``gib`` GiB of a graphics card's memory, and raises above it the error it raises
    on a card that has no more. Nothing without a limit, for a process whose PyTorch doesn't use a card, or on a card that
    has no more."""
    torch = sys.modules.get("torch")
    if gib is None or torch is None or not torch.cuda.is_initialized():
        return
    for card in range(torch.cuda.device_count()):
        share = gib * 2.0 ** 30 / torch.cuda.get_device_properties(card).total_memory
        if share < 1.0:
            torch.cuda.set_per_process_memory_fraction(share, card)


def _jsonable(value):
    """Convert numpy scalars/arrays and nested containers into plain JSON-serializable values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item") and not isinstance(value, (list, tuple, dict)):
        try:
            return _jsonable(value.item())
        except Exception:  # noqa: BLE001 - fall through to the generic cases
            pass
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    return str(value)


def _load_worker(target, as_module):
    if as_module:
        return importlib.import_module(target)
    path = os.path.abspath(target)
    if not os.path.isfile(path):
        raise FileNotFoundError("worker script not found: %s" % path)
    sys.path.append(os.path.dirname(path))  # the worker may import its siblings; installed packages win
    spec = importlib.util.spec_from_file_location("srbf_worker_script", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["srbf_worker_script"] = module
    spec.loader.exec_module(module)
    return module


def _worker_sha256(worker):
    """The SHA-256 of the worker's source file (the script, or the module's file); None for a module without one."""
    path = getattr(worker, "__file__", None)
    if not path or not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _packages():
    """Every distribution installed in the worker's interpreter, name to version, sorted by name. A name installed
    twice on the path keeps the version listed first, which is the one an import finds. Python 3.7 has no
    ``importlib.metadata``; there setuptools' ``pkg_resources`` lists them."""
    try:
        from importlib import metadata
        found = [(d.metadata["Name"], d.version) for d in metadata.distributions()]
    except ImportError:
        import pkg_resources
        found = [(d.project_name, d.version) for d in pkg_resources.working_set]
    packages = {}
    for name, version in found:
        if name:
            packages.setdefault(str(name), str(version))
    return dict(sorted(packages.items(), key=lambda item: item[0].lower()))


def _environment(worker):
    """What ran besides the worker's own report: its source file's hash and the packages of its interpreter. A
    listing that fails is named (``packages_error``), not left out."""
    out = {"worker_sha256": _worker_sha256(worker), "packages": None}
    try:
        out["packages"] = _packages()
    except Exception as exc:  # noqa: BLE001 - recorded, and the worker still serves
        out["packages_error"] = "%s: %s" % (type(exc).__name__, exc)
    return out


def _unwritable(exc):
    """Whether ``exc`` is ``srbf_worker_helpers.Unwritable``, however the worker imported the helpers (next to this
    file, as ``srbf_worker_helpers``, or as ``srbf.worker.srbf_worker_helpers``)."""
    return any(cls.__name__ == "Unwritable" and cls.__module__.rsplit(".", 1)[-1] == "srbf_worker_helpers"
               for cls in type(exc).__mro__)


def _result(msg_id):
    return {"type": "result", "id": msg_id, "expression": None, "fit_time": None, "y_pred": None,
            "y_pred_val": None, "constants": None, "candidates": None, "candidates_dropped": 0, "candidate_values": None,
            "extra": {}, "error": None}


def _packed(values, points):
    """One number per point as the base64 text of its little-endian float64 bytes; raises where ``values`` is not that."""
    if values is None:
        raise ValueError("the call returned None")
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    elif hasattr(values, "to_numpy"):
        values = values.to_numpy()
    if hasattr(values, "dtype") and hasattr(values, "astype"):
        if getattr(values.dtype, "kind", "") == "c":
            raise TypeError("the call returned complex numbers")
        values = values.astype("<f8").reshape(-1)
        given, data = int(values.size), values.tobytes()
    else:
        numbers = array.array("d", [float(v[0]) if isinstance(v, (list, tuple)) and len(v) == 1 else float(v)
                                    for v in values])
        if sys.byteorder == "big":
            numbers.byteswap()
        given, data = len(numbers), numbers.tobytes()
    if given != points:
        raise ValueError("the call returned %d values for %d points" % (given, points))
    return base64.b64encode(data).decode("ascii")


def _prediction(predict, candidate, x, x_val):
    """What the method's own prediction gives for one formula on both sets of points, or why it gives nothing."""
    out = {"fit": None, "val": None, "error": None, "lost": False, "exit_code": None}
    try:
        for name, rows in (("fit", x), ("val", x_val)):
            if rows:
                out[name] = _packed(predict(candidate, rows), len(rows))
    except Exception as exc:  # noqa: BLE001 - this formula has no values; the others are asked for theirs
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
        out["lost"] = bool(getattr(exc, "lost", False))
        code = getattr(exc, "exit_code", None)
        out["exit_code"] = code if isinstance(code, int) else None
    return out


def _stored_prediction(of_form, form, x, x_val):
    """:func:`_prediction` for a candidate that srbf stored, whose own prediction ``of_form(form)`` gives back."""
    try:
        predict = of_form(form)
    except Exception as exc:  # noqa: BLE001 - this formula has no values; the others are asked for theirs
        return {"fit": None, "val": None, "error": "%s: %s" % (type(exc).__name__, exc), "lost": False}
    return _prediction(lambda _, rows: predict(rows), None, x, x_val)


def _predictions_in_copies(predict, wanted, x, x_val, limit):
    """:func:`_prediction` for each of ``wanted``, made in a copy of this process. A copy that ends, or does not answer within
    ``limit`` seconds, costs the formula it was asked for, and a new copy goes on with the next one. No copy and no pipe is
    left behind, also when the caller stops before the last formula."""
    done = 0
    while done < len(wanted):
        reading, writing = os.pipe()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # Python warns of a copy of a process with threads; this one only predicts
            pid = os.fork()
        if pid == 0:
            code = 1
            try:
                os.close(reading)
                with os.fdopen(writing, "w", encoding="utf-8") as out:
                    for candidate in wanted[done:]:
                        out.write(json.dumps(_prediction(predict, candidate, x, x_val)) + "\n")
                        out.flush()
                code = 0
            finally:
                os._exit(code)
        os.close(writing)
        received, late, ended = b"", False, False
        try:
            while done < len(wanted) and not (late or ended):
                until = time.monotonic() + limit
                while b"\n" not in received and not (late or ended):
                    left = until - time.monotonic()
                    late = left <= 0 or not select.select([reading], [], [], left)[0]
                    if not late:
                        more = os.read(reading, 1 << 20)
                        ended, received = not more, received + more
                if b"\n" in received:
                    line, received = received.split(b"\n", 1)
                    done += 1
                    yield json.loads(line.decode("utf-8"))
        finally:
            os.close(reading)
            if done < len(wanted) and not ended:     # it hangs, or nobody asks for the rest
                os.kill(pid, signal.SIGKILL)
            _, status = os.waitpid(pid, 0)
        if done < len(wanted):
            code = None
            if late:
                why = "the call did not return within %g s" % limit
            elif os.WIFSIGNALED(status):
                code, why = -os.WTERMSIG(status), "the process ended in the call (signal %d)" % os.WTERMSIG(status)
            else:
                code, why = os.WEXITSTATUS(status), "the process ended in the call (exit code %d)" % os.WEXITSTATUS(status)
            done += 1
            yield {"fit": None, "val": None, "error": why, "lost": False, "exit_code": code}


def _end_with_srbf():
    """Have the system kill this process as soon as the one that started it is gone: in a call that never returns it would
    not notice. On Linux; elsewhere it ends when it finds nothing to read any more."""
    try:
        import ctypes

        ctypes.CDLL(None).prctl(1, int(signal.SIGKILL))      # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 - not Linux
        pass


def _texts(candidates):
    """Every candidate as a string, in order, and how many entries were missing (``None``); srbf's
    ``candidates.candidate_texts`` is the same rule."""
    kept, missing = [], 0
    for candidate in candidates:
        if candidate is None:
            missing += 1
            continue
        kept.append(str(candidate))
    return kept, missing


def _extras(extras, candidates):
    """The worker's per-candidate values (``candidate_extras``) as JSON values, each list aligned with ``candidates``
    and without the entries of the candidates ``_texts`` leaves out (``None``); srbf's ``candidates.aligned_extras``
    is the same rule. A value list of another length raises."""
    if not isinstance(extras, dict):
        raise TypeError("candidate_extras must be a dict of lists, one value per candidate, got %r"
                        % type(extras).__name__)
    keep = [candidate is not None for candidate in candidates]
    out = {}
    for name, values in extras.items():
        values = list(values)
        if len(values) != len(keep):
            raise ValueError("candidate_extras[%r] has %d values for %d candidates" % (name, len(values), len(keep)))
        out[str(name)] = [_jsonable(value) for value, kept in zip(values, keep) if kept]
    return out


def _wanted(reply, listed, which):
    """The formulas whose own values follow an answer, each as srbf's name for it (None for the answer, else its position
    among the candidates sent) and the worker's (None, else its position in ``candidates``). ``which`` is ``all``, ``answer``
    or ``none``. The candidate that is the answer is not asked for again. A worker that names no answer is asked for every
    candidate, since srbf picks the answer among them by these values."""
    if which == "none":
        return []
    positions = [i for i, candidate in enumerate(listed) if candidate is not None]
    if reply["expression"] is None:
        return list(enumerate(positions))
    if which == "answer":
        return [(None, None)]
    texts = reply["candidates"] or []
    answer = texts.index(reply["expression"]) if reply["expression"] in texts else None
    return [(None, None)] + [(k, i) for k, i in enumerate(positions) if k != answer]


def _takes_warmup(setup):
    """Whether a worker's ``setup`` takes the ``warmup`` keyword (``setup(state, options, *, warmup)``)."""
    try:
        parameters = inspect.signature(setup).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.kind == p.VAR_KEYWORD or (p.name == "warmup" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
               for p in parameters)


def serve(worker, target, rfile, wfile):
    """Serve the protocol for ``worker`` on the line-oriented ``rfile``/``wfile``; returns the exit code."""
    def send(obj):
        wfile.write(json.dumps(obj, allow_nan=True) + "\n")
        wfile.flush()

    fit = getattr(worker, "fit", None)
    if not callable(fit):
        send({"type": "error", "error": "worker %s defines no fit()" % target})
        return 3
    stored = getattr(worker, "stored", None)

    state = None
    of_form = None
    options = {}
    for line in rfile:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as exc:
            send({"type": "error", "error": "malformed request: %s" % exc})
            continue
        kind = msg.get("type")
        if kind == "init" and msg.get("stored"):
            if msg.get("end_with_srbf"):
                _end_with_srbf()
            try:
                if not callable(stored):
                    raise TypeError("worker %s defines no stored(), which predicts with stored candidates" % target)
                started = time.perf_counter()
                of_form = stored(msg.get("options") or {})
                load_time = time.perf_counter() - started
            except Exception:  # noqa: BLE001 - the whole traceback goes back to srbf
                send({"type": "error", "error": traceback.format_exc()})
                return 1
            send(dict({"type": "ready", "python": sys.executable, "version": sys.version.split()[0], "worker": target,
                       "info": {}, "load_time": load_time, "setup_time": None, "predicts_stored": True},
                      **_environment(worker)))
        elif kind == "init":
            options = msg.get("options") or {}
            try:
                started = time.perf_counter()
                load = getattr(worker, "load", None)
                state = load(options) if callable(load) else None
                load_time = time.perf_counter() - started
                limit_card_memory(msg.get("card_memory_gib"))
                setup_time = None
                setup = getattr(worker, "setup", None)
                if callable(setup):
                    started = time.perf_counter()
                    if _takes_warmup(setup):
                        prepared = setup(state, options, warmup=bool(msg.get("warmup")))
                    else:
                        prepared = setup(state, options)
                    setup_time = time.perf_counter() - started
                    if prepared is not None:
                        state = prepared
                info_fn = getattr(worker, "info", None)
                info = info_fn(state) if callable(info_fn) else {}
            except Exception:  # noqa: BLE001 - the whole traceback goes back to srbf
                send({"type": "error", "error": traceback.format_exc()})
                return 1
            ready = {"type": "ready", "python": sys.executable, "version": sys.version.split()[0],
                     "worker": target, "info": _jsonable(info or {}), "load_time": load_time,
                     "setup_time": setup_time, "predicts_stored": callable(stored)}
            ready.update(_environment(worker))
            send(ready)
        elif kind == "stored" and of_form is not None:
            x, x_val = msg["x"], msg.get("x_val") or []
            for i, form in enumerate(msg["forms"]):
                send(dict(_stored_prediction(of_form, form, x, x_val), type="prediction", id=msg.get("id"), candidate=i))
        elif kind == "fit":
            reply, predict, wanted, in_copies = _result(msg.get("id")), None, [], False
            started = time.perf_counter()
            try:
                out = fit(msg["x"], msg["y"], x_val=msg.get("x_val") or [], variables=msg.get("variables") or [],
                          meta=msg.get("meta") or {}, options=options, state=state)
                elapsed = time.perf_counter() - started
                if not isinstance(out, dict) or not {"expression", "candidates", "error"} & set(out):
                    raise TypeError("fit() must return a dict with an 'expression' key (or 'candidates', or an 'error' "
                                    "key to fail the problem), got %r" % type(out).__name__)
                for key in ("expression", "y_pred", "y_pred_val", "constants"):
                    reply[key] = _jsonable(out.get(key))
                if reply["expression"] is not None:
                    reply["expression"] = str(reply["expression"])
                listed = []
                if out.get("candidates") is not None:
                    listed = list(out["candidates"])
                    reply["candidates"], reply["candidates_dropped"] = _texts(listed)
                    try:
                        if out.get("candidate_extras") is not None:
                            reply["candidate_extras"] = _extras(out["candidate_extras"], listed)
                        if out.get("candidate_values") is not None:
                            values = {"candidate_values": out["candidate_values"]}
                            reply["candidate_values"] = _extras(values, listed)["candidate_values"]
                    except (TypeError, ValueError):
                        # values that cannot be matched to their candidates: the worker's code, not the method
                        reply["error_class"] = "infra"
                        raise
                reply["fit_time"] = float(out.get("fit_time", elapsed))
                reply["extra"] = _jsonable(out.get("extra") or {})
                predict, in_copies = out.get("predict"), bool(out.get("predict_in_fork"))
                if out.get("error") is not None:
                    reply["error"] = str(out["error"])
                    if out.get("exit_code") is not None:
                        reply["exit_code"] = int(out["exit_code"])
            except Exception as exc:  # noqa: BLE001 - reported per sample, the worker stays up
                reply["fit_time"] = time.perf_counter() - started
                reply["error"] = traceback.format_exc(limit=12)
                if _unwritable(exc):
                    # the method answered and srbf cannot write the answer down: srbf's failure, not the method's
                    reply["error_class"] = "infra"
                    if exc.fit_time is not None:
                        reply["fit_time"] = float(exc.fit_time)
                    reply["extra"] = _jsonable(exc.extra)
            if callable(predict) and reply["error"] is None:
                wanted = _wanted(reply, listed, msg.get("predict", "all"))
            if wanted:
                reply["to_follow"] = [key for key, _ in wanted]
            send(reply)
            if wanted:
                asked = [candidate for _, candidate in wanted]
                x, x_val, limit = msg["x"], msg.get("x_val") or [], float(msg.get("predict_limit") or PREDICT_LIMIT_S)
                given = (_predictions_in_copies(predict, asked, x, x_val, limit) if in_copies and hasattr(os, "fork")
                         else (_prediction(predict, candidate, x, x_val) for candidate in asked))
                for values, (key, _) in zip(given, wanted):     # `given` first: it then runs to its end and tidies up
                    send(dict(values, type="prediction", id=reply["id"], candidate=key))
            out = predict = given = None    # the function can hold a process or a model, which goes before the next problem
        elif kind == "close":
            send({"type": "closed"})
            return 0
        else:
            send({"type": "error", "error": "unknown request type %r" % (kind,)})
    return 0


def _parse_args(argv):
    args = list(argv[1:])
    connect = None
    as_module = False
    target = None
    while args:
        a = args.pop(0)
        if a == "--connect" and args:
            connect = args.pop(0)
        elif a == "--module":
            as_module = True
        elif target is None:
            target = a
        else:
            return None
    if connect is None or target is None or ":" not in connect:
        return None
    host, port = connect.rsplit(":", 1)
    return host, int(port), target, as_module


def main(argv):
    parsed = _parse_args(argv)
    if parsed is None:
        sys.stderr.write(USAGE + "\n")
        return 2
    host, port, target, as_module = parsed
    # srbf_worker_helpers.py sits next to this file; make it importable in the foreign interpreter.
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    sock = socket.create_connection((host, port), timeout=60)
    sock.settimeout(None)
    # The values that follow an answer are small messages right after another one. TCP would hold each back until the one
    # before it is confirmed, which the other side puts off for 40 ms.
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    rfile = sock.makefile("r", encoding="utf-8")
    wfile = sock.makefile("w", encoding="utf-8")
    try:
        try:
            worker = _load_worker(target, as_module)
        except Exception:  # noqa: BLE001 - srbf reads this from the error line
            wfile.write(json.dumps({"type": "error", "error": traceback.format_exc()}) + "\n")
            wfile.flush()
            return 3
        try:
            return serve(worker, target, rfile, wfile)
        except KeyboardInterrupt:
            return 130
    finally:
        for stream in (wfile, rfile):
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass
        sock.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
