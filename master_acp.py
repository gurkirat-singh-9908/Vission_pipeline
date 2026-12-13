import atexit
import base64
import json
import os
import queue
import select
import shutil
import signal
import subprocess
import threading
import time
import cv2
import numpy as np

AGY_BIN = shutil.which("agy") or os.path.expanduser("~/.local/bin/agy")
DEFAULT_CMD = [AGY_BIN, "acp", "--dangerously-skip-permissions", "--include-default-customizations=false"]
MODEL_ID = "gemini-4-hydrogen-low"
_VALID_REASONS = ("initial", "periodic", "closeup")
_VALID_HINTS = ("hand_carried", "autonomous", "static")
_VALID_RIGIDITY = ("rigid", "articulated", "deformable")


def _encode_jpg(img: np.ndarray, max_side: int, min_side: int = 0, quality: int = 90) -> str:
    """Resize preserving aspect ratio (upscaling tiny crops for crisp JPEG) and base64-encode."""
    if img is None or img.size == 0:
        return ""
    h, w = img.shape[:2]
    m = max(1, h, w)
    sc = min(1.0, float(max_side) / m)
    if min_side > 0 and m < min_side:
        sc = min(float(max_side) / m, float(min_side) / m)
    if abs(sc - 1.0) > 1e-3:
        interp = cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA
        img = cv2.resize(img, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=interp)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _extract_json(text: str) -> dict | None:
    """Extract the final JSON object from ACP response text, tolerating prose or code fences."""
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e <= s:
        return None
    try:
        obj = json.loads(text[s : e + 1])
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for i in range(len(text) - 1, -1, -1):
        if text[i] == "{":
            try:
                obj, _ = dec.raw_decode(text, i)
                if isinstance(obj, dict) and "name" in obj:
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def _build_prompt(job: dict) -> str:
    reason = job["reason"]
    prev = job.get("prev_label") or "unknown"
    if reason == "closeup":
        trig = (
            f"CLOSE-UP re-identification (target scaled up in view; prior label={prev!r}). "
            "Read visible logos, text, buttons, hinges, or caps now and upgrade to the exact product/brand name."
        )
    elif reason == "periodic":
        trig = (
            f"PERIODIC re-identification refresh (prior label={prev!r}). "
            "Inspect this fresh angle/state and refine or correct to the exact product/brand name."
        )
    else:
        trig = "INITIAL identification of newly selected target."
    return (
        "You are the vision master model for a self-learning object tracker. "
        "Image 1 is the tight target crop; Image 2 is the full scene with a green selection box. "
        f"Trigger: {trig} "
        f"Crop size px: {job['crop_wh']}; local metrics: {json.dumps(job['stats'])}. "
        "YOU MUST run a web search using visual clues (brand text, logo, plug prongs, bottle cap, "
        "hinge/LED, buttons, book title) to identify the EXACT product, brand, or specific household item "
        "(e.g., 'All-Out mosquito repellent', 'boAt earbuds charging case', 'AC remote control', 'The Art of War book') "
        "and confirm its real physical size [w,h,d] in meters and rigidity. "
        "NEVER return generic placeholders like 'white object', 'black object', 'small figurine', "
        "'electronics case', 'device', 'thing', or 'item'. "
        "Set rigidity: 'rigid' (bottle, plug-in unit, remote, vase), "
        "'articulated' (hinged earbuds case, book, folding tool), or 'deformable' (cloth, soft bag). "
        "Set interaction_hint: 'hand_carried' (handheld/tabletop item moved by hand), "
        "'autonomous' (self-moving: RC car, robot, person, pet), or 'static' (fixed furniture/fixture). "
        "Keep 'name' concise (<=38 chars). Reply ONLY with raw JSON: "
        '{"name":str,"rigidity":"rigid"|"articulated"|"deformable",'
        '"interaction_hint":"hand_carried"|"autonomous"|"static",'
        '"material":str,"feature_weights":{"color":float(0.15-0.65),"texture":float(0.15-0.65),"shape":float(0.05-0.55)},'
        '"learning_rate":float(0.02-0.15),"scale_adapt":bool,'
        '"approx_size_m":[w,h,d],"notes":str}.'
    )


def _normalize_result(parsed: dict, job: dict, elapsed_s: float) -> dict:
    out = dict(parsed)
    out["name"] = str(out.get("name", "")).strip()
    rig = str(out.get("rigidity", "")).strip().lower()
    if rig in _VALID_RIGIDITY:
        out["rigidity"] = rig
    hint = str(out.get("interaction_hint", "")).strip().lower().replace("-", "_").replace(" ", "_")
    if hint not in _VALID_HINTS:
        hint = "static" if "static" in hint else ("autonomous" if "auto" in hint else "hand_carried")
    out["interaction_hint"] = hint
    out["_job_id"] = job["job_id"]
    out["_reason"] = job["reason"]
    out["_elapsed_s"] = round(elapsed_s, 2)
    return out


class ACPAnalyzer:
    """Async Antigravity ACP master model client (`agy acp` stdio JSON-RPC)."""

    def __init__(self, cmd: list[str] | None = None, cwd: str | None = None, model_id: str = MODEL_ID):
        self._cmd = cmd or list(DEFAULT_CMD)
        self._cwd = cwd or os.path.dirname(os.path.abspath(__file__))
        self._model_id = model_id
        self._state_lock = threading.Lock()
        self._work_cv = threading.Condition(self._state_lock)
        self._proc_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._results: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._rx_buf = bytearray()
        self._req_id = 0
        self._initialized = False
        self._can_close_session = False
        self._epoch = 0
        self._superseded_ids: set[int] = set()
        self._pending: dict | None = None
        self._inflight: dict | None = None
        self._active_sid: str | None = None
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        atexit.register(self.close)

    @property
    def is_busy(self) -> bool:
        """True when a query is currently running or queued."""
        with self._state_lock:
            return self._inflight is not None or self._pending is not None

    @property
    def inflight_reason(self) -> str | None:
        with self._state_lock:
            cur = self._inflight or self._pending
            return cur["reason"] if cur else None

    @property
    def inflight_job_id(self) -> int | None:
        with self._state_lock:
            cur = self._inflight or self._pending
            return cur["job_id"] if cur else None

    def _proc_alive(self) -> bool:
        with self._proc_lock:
            return self._proc is not None and self._proc.poll() is None

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen):
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass
        for sig, fn, wait_s in ((signal.SIGTERM, proc.terminate, 2.0), (signal.SIGKILL, proc.kill, 1.0)):
            try:
                if proc.poll() is None:
                    if hasattr(os, "killpg"):
                        os.killpg(os.getpgid(proc.pid), sig)
                    else:
                        fn()
                proc.wait(timeout=wait_s)
                return
            except ProcessLookupError:
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
                return
            except Exception:
                continue

    def _kill_proc(self):
        with self._proc_lock:
            proc = self._proc
            self._proc = None
            self._initialized = False
            self._can_close_session = False
        if proc is not None:
            self._terminate_proc(proc)

    def _spawn(self) -> bool:
        if self._stop.is_set():
            return False
        if self._proc_alive() and self._initialized:
            return True
        if not self._cmd or not self._cmd[0]:
            return False
        self._initialized = False
        self._can_close_session = False
        self._rx_buf.clear()
        try:
            proc = subprocess.Popen(
                self._cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                start_new_session=True,
            )
            with self._proc_lock:
                if self._stop.is_set():
                    self._terminate_proc(proc)
                    return False
                self._proc = proc
            r1, _ = self._rpc("initialize", {
                "protocolVersion": 1,
                "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
                "clientInfo": {"name": "vission_pipeline", "version": "3.0"},
            }, timeout=15.0)
            res = (r1 or {}).get("result")
            self._initialized = isinstance(res, dict)
            if self._initialized:
                caps = res.get("agentCapabilities") or {}
                sess_caps = caps.get("sessionCapabilities") or caps.get("session_capabilities") or {}
                self._can_close_session = isinstance(sess_caps, dict) and ("close" in sess_caps)
            else:
                print(f"[ACP] initialize failed (cmd={self._cmd[0]})", flush=True)
                self._kill_proc()
            return self._initialized
        except Exception as exc:
            print(f"[ACP] spawn error: {exc}", flush=True)
            self._kill_proc()
            return False

    def _send(self, payload: dict) -> bool:
        data = (json.dumps(payload) + "\n").encode("utf-8")
        with self._send_lock:
            proc = self._proc
            if not proc or not proc.stdin or proc.poll() is not None:
                return False
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
                return True
            except (OSError, ValueError):
                return False

    def _cancel_session(self, sid: str | None):
        if sid:
            self._send({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}})

    def _readline(self, fd: int, deadline: float) -> str | None:
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl != -1:
                line = bytes(self._rx_buf[:nl]).decode("utf-8", errors="replace")
                del self._rx_buf[: nl + 1]
                return line
            wait = deadline - time.monotonic()
            if wait <= 0 or self._stop.is_set():
                return None
            try:
                ready, _, _ = select.select([fd], [], [], min(0.25, wait))
                if not ready:
                    continue
                chunk = os.read(fd, 4096)
            except (OSError, ValueError):
                return None
            if not chunk:
                return None
            self._rx_buf.extend(chunk)

    def _rpc(self, method: str, params: dict, timeout: float = 25.0) -> tuple[dict | None, str]:
        proc = self._proc
        if not proc or not proc.stdout or proc.poll() is not None:
            return None, ""
        try:
            fd = proc.stdout.fileno()
        except (OSError, ValueError):
            return None, ""
        self._req_id += 1
        rid = self._req_id
        if not self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}):
            return None, ""

        chunks: list[str] = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._stop.is_set():
            line = self._readline(fd, deadline)
            if line is None:
                break
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue

            if msg.get("method") == "session/request_permission" and "id" in msg:
                self._send({"jsonrpc": "2.0", "id": msg["id"], "result": {"outcome": {"kind": "allow_once"}}})
                continue

            if msg.get("method") == "session/update":
                upd = msg.get("params", {}).get("update", {})
                if upd.get("sessionUpdate") == "agent_message_chunk":
                    cnt = upd.get("content", {})
                    if cnt.get("type") == "text":
                        chunks.append(cnt.get("text", ""))
                continue

            if msg.get("id") == rid:
                return msg, "".join(chunks)
        return None, "".join(chunks)

    def _is_stale(self, job: dict) -> bool:
        with self._state_lock:
            return self._stop.is_set() or job["epoch"] != self._epoch or job["job_id"] in self._superseded_ids

    def _query_once(self, job: dict) -> dict:
        base_err = {"_job_id": job["job_id"], "_reason": job["reason"]}
        if not self._spawn():
            return {**base_err, "_error": "acp_unavailable"}
        sess_msg, _ = self._rpc("session/new", {"cwd": self._cwd, "mcpServers": []}, timeout=12.0)
        sid = (sess_msg or {}).get("result", {}).get("sessionId")
        if not sid:
            self._kill_proc()
            return {**base_err, "_error": "session_failed"}

        with self._state_lock:
            self._active_sid = sid
        try:
            if self._is_stale(job):
                return {**base_err, "_error": "cancelled"}
            if self._model_id:
                self._rpc("session/set_model", {"sessionId": sid, "modelId": self._model_id}, timeout=6.0)
            if self._is_stale(job):
                return {**base_err, "_error": "cancelled"}

            blocks: list[dict] = [{"type": "text", "text": _build_prompt(job)}]
            if job["crop_b64"]:
                blocks.append({"type": "image", "mimeType": "image/jpeg", "data": job["crop_b64"]})
            if job["full_b64"]:
                blocks.append({"type": "image", "mimeType": "image/jpeg", "data": job["full_b64"]})

            t0 = time.monotonic()
            print(f"[ACP] analyzing ({job['reason']}, job={job['job_id']})...", flush=True)
            resp, text = self._rpc("session/prompt", {"sessionId": sid, "prompt": blocks}, timeout=50.0)
            elapsed = time.monotonic() - t0
            stop_reason = (resp or {}).get("result", {}).get("stopReason")
            if self._is_stale(job) or stop_reason == "cancelled":
                return {**base_err, "_error": "cancelled"}

            parsed = _extract_json(text)
            if parsed and str(parsed.get("name", "")).strip():
                norm = _normalize_result(parsed, job, elapsed)
                print(
                    f"[ACP] {job['reason']} in {elapsed:.1f}s -> {norm['name']} "
                    f"({norm.get('rigidity')}/{norm['interaction_hint']})",
                    flush=True,
                )
                return norm

            if resp is None and not self._stop.is_set():
                self._kill_proc()
            err = "bad_json" if resp else "timeout"
            print(f"[ACP] fallback ({err}, {job['reason']}) after {elapsed:.1f}s", flush=True)
            return {**base_err, "_error": err, "_elapsed_s": round(elapsed, 2)}
        finally:
            with self._state_lock:
                self._active_sid = None
            if self._can_close_session and not self._stop.is_set() and self._proc_alive():
                self._rpc("session/close", {"sessionId": sid}, timeout=3.0)

    def _run(self):
        self._spawn()
        while not self._stop.is_set():
            with self._work_cv:
                while self._pending is None and not self._stop.is_set():
                    self._work_cv.wait(timeout=0.3)
                if self._stop.is_set():
                    break
                job = self._pending
                self._pending = None
                self._inflight = job
            res = self._query_once(job)
            with self._work_cv:
                epoch_ok = (
                    (job["epoch"] == self._epoch)
                    and (job["job_id"] not in self._superseded_ids)
                    and not self._stop.is_set()
                )
                self._superseded_ids.discard(job["job_id"])
                self._inflight = None
            if epoch_ok:
                self._results.put(res)

    def _should_skip(self, reason: str, force: bool) -> bool:
        if force or reason == "initial":
            return False
        if reason == "periodic":
            return self._inflight is not None or self._pending is not None
        if reason == "closeup":
            return (
                (self._inflight is not None and self._inflight["reason"] == "closeup")
                or (self._pending is not None and self._pending["reason"] == "closeup")
            )
        return False

    def _drain_results(self):
        while not self._results.empty():
            try:
                self._results.get_nowait()
            except queue.Empty:
                break

    def cancel_inflight(self):
        """Abort any queued/active ACP lookup (e.g., on target drop)."""
        with self._work_cv:
            self._epoch += 1
            self._pending = None
            sid = self._active_sid
        self._drain_results()
        if sid:
            self._cancel_session(sid)

    def analyze_async(
        self,
        job_id: int,
        crop_bgr: np.ndarray,
        full_bgr: np.ndarray,
        stats: dict,
        reason: str = "initial",
        prev_label: str = "",
        force: bool = False,
    ) -> bool:
        """Queue an ACP identification request ('initial' | 'periodic' | 'closeup'). Returns False if skipped."""
        if self._stop.is_set():
            return False
        reason = reason if reason in _VALID_REASONS else "initial"
        with self._work_cv:
            if self._should_skip(reason, force):
                return False

        ch, cw = (crop_bgr.shape[:2] if crop_bgr is not None and crop_bgr.size else (0, 0))
        crop_b64 = _encode_jpg(crop_bgr, 480, min_side=128, quality=92)
        full_b64 = _encode_jpg(full_bgr, 640, min_side=0, quality=88)
        stats_copy = dict(stats) if stats else {}
        prev = (prev_label or str(stats_copy.get("prev_label", ""))).strip()

        sid_to_cancel: str | None = None
        with self._work_cv:
            if self._stop.is_set() or self._should_skip(reason, force):
                return False
            if reason == "initial":
                self._epoch += 1
                sid_to_cancel = self._active_sid
                self._drain_results()
            elif reason == "closeup" and self._inflight and self._inflight["reason"] == "periodic":
                sid_to_cancel = self._active_sid
                self._superseded_ids.add(self._inflight["job_id"])
            self._pending = {
                "job_id": job_id,
                "reason": reason,
                "prev_label": prev,
                "epoch": self._epoch,
                "crop_wh": [int(cw), int(ch)],
                "crop_b64": crop_b64,
                "full_b64": full_b64,
                "stats": stats_copy,
            }
            self._work_cv.notify_all()
        if sid_to_cancel:
            self._cancel_session(sid_to_cancel)
        return True

    def poll_result(self) -> dict | None:
        latest = None
        while not self._results.empty():
            latest = self._results.get_nowait()
        return latest

    def close(self):
        with self._work_cv:
            if self._stop.is_set():
                return
            self._stop.set()
            self._epoch += 1
            self._pending = None
            sid = self._active_sid
            self._work_cv.notify_all()
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        if sid:
            self._cancel_session(sid)
        self._kill_proc()
        if self._worker.is_alive() and threading.current_thread() is not self._worker:
            self._worker.join(timeout=2.0)
