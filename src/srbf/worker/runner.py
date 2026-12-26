"""The srbf worker runner: runs a model-side worker script inside ITS OWN interpreter and speaks
the srbf worker protocol over a local socket.

Standard library only, executed by path (``<python> runner.py --connect 127.0.0.1:PORT <worker.py>``
or ``... --module some.module``): the model's environment needs neither srbf nor any of its
dependencies. The protocol travels over the socket srbf listens on; the worker's stdin, stdout
and stderr stay plain streams (srbf captures them into its log), so a runtime that seizes or
closes them, as Julia does under PySR, cannot touch the protocol.

Protocol, one JSON object per line (``NaN``/``Infinity`` allowed: both ends are Python)::

    -> {"type": "init", "options": {...}, "warmup": false}
    <- {"type": "ready", "python": "...", "version": "3.x.y", "worker": "...", "info": {...},
        "load_time": 0.5, "setup_time": 2.1 | null, "worker_sha256": "..." | null,
        "packages": {"numpy": "2.1.0", ...} | null, "packages_error": "..." (only when listing failed)}
    -> {"type": "fit", "id": 7, "x": [[...], ...], "y": [...], "x_val": [[...], ...],
        "variables": ["x1", ...], "meta": {...},
        "own_values": false (only when the functions below are not to be called)}
    <- {"type": "result", "id": 7, "expression": "...", "fit_time": 1.23,
        "y_pred": [...] | null, "y_pred_val": [...] | null, "constants": [...] | null,
        "own_values": [...] | null, "own_values_val": [...] | null,
        "candidates": ["...", ...] | null, "candidates_dropped": 0, "extra": {...}, "error": null | "...",
        "exit_code": -9 (only when a process the fit ran in died),
        "to_follow": ["own_values", ...] (only when the worker handed over functions for them),
        "not_called": ["own_values", ...] (instead of it, when the request said not to call them)}
    <- {"type": "own_values", "id": 7, "name": "own_values", "values": [...] | null, "extra": {...},
        "error": null | "..."}                              (one for each name in "to_follow", in this order)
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
    predictions, which are scored; srbf evaluates the expression itself when they are absent), ``constants``,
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
    ``own_values`` and ``own_values_val``: what the method's own prediction call gives on ``x`` and on
    ``x_val``, for a worker whose expression is scored; srbf records their error and scores none of it. Each is
    a list of numbers, or a function without arguments that returns one. The runner calls a function once the
    whole answer has been sent, and sends what it gives in a message of its own, so that a call that raises,
    ends the process or does not return costs these values and never the answer, and is part of no time. A
    function may also return ``{"values": [...], "extra": {...}}``, with columns that describe the values
    (names that start with ``own_`` or ``predict_``). It is not called for srbf's warm-up problem, nor
    ``own_values_val`` without validation points, nor in the rest of a run in which the calls of three problems
    in a row ended the process or did not return.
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

``ready`` reports the seconds ``load`` and ``setup`` took (``setup_time`` is null without a
``setup``); srbf records them in the run's metadata, never in a fit time. srbf's own warm-up
problem, when the run asks for one, arrives as an ordinary ``fit`` whose ``meta`` says
``"warmup": true``; its answer is discarded.
"""
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import socket
import sys
import time
import traceback

USAGE = ("usage: python runner.py --connect HOST:PORT <worker.py>\n"
         "       python runner.py --connect HOST:PORT --module <importable.module>")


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


#: What a worker may hand over as a function, which is called once the answer has been sent.
OWN_VALUES = ("own_values", "own_values_val")


def _result(msg_id):
    return {"type": "result", "id": msg_id, "expression": None, "fit_time": None, "y_pred": None,
            "y_pred_val": None, "own_values": None, "own_values_val": None, "constants": None, "candidates": None,
            "candidates_dropped": 0, "extra": {}, "error": None}


def _own_values(call):
    """What a worker's function gives: its values and the columns that describe them, or why it raised."""
    try:
        given = call()
        values, extra = (given["values"], given.get("extra")) if isinstance(given, dict) else (given, None)
        return {"values": _jsonable(values), "extra": _jsonable(extra or {}),
                "error": "the call returned None" if values is None else None}
    except Exception as exc:  # noqa: BLE001 - the answer has been sent: this costs the values only
        return {"values": None, "extra": {}, "error": "%s: %s" % (type(exc).__name__, exc)}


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

    state = None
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
        if kind == "init":
            options = msg.get("options") or {}
            try:
                started = time.perf_counter()
                load = getattr(worker, "load", None)
                state = load(options) if callable(load) else None
                load_time = time.perf_counter() - started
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
                     "setup_time": setup_time}
            ready.update(_environment(worker))
            send(ready)
        elif kind == "fit":
            reply, calls = _result(msg.get("id")), []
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
                for key in OWN_VALUES:
                    if callable(out.get(key)):
                        calls.append((key, out[key]))
                    else:
                        reply[key] = _jsonable(out.get(key))
                if reply["expression"] is not None:
                    reply["expression"] = str(reply["expression"])
                if out.get("candidates") is not None:
                    listed = list(out["candidates"])
                    reply["candidates"], reply["candidates_dropped"] = _texts(listed)
                    if out.get("candidate_extras") is not None:
                        try:
                            reply["candidate_extras"] = _extras(out["candidate_extras"], listed)
                        except (TypeError, ValueError):
                            # values that cannot be matched to their candidates: the worker's code, not the method
                            reply["error_class"] = "infra"
                            raise
                reply["fit_time"] = float(out.get("fit_time", elapsed))
                reply["extra"] = _jsonable(out.get("extra") or {})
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
            if reply["error"] is not None or (msg.get("meta") or {}).get("warmup"):
                calls = []
            calls = [(key, call) for key, call in calls if key != "own_values_val" or msg.get("x_val")]
            if calls:
                called = msg.get("own_values") is not False
                reply["to_follow" if called else "not_called"] = [key for key, _ in calls]
                calls = calls if called else []
            send(reply)
            for key, call in calls:
                follows = {"type": "own_values", "id": reply["id"], "name": key}
                follows.update(_own_values(call))
                send(follows)
            out = calls = call = None   # a function can hold a process or a model, which goes before the next problem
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
