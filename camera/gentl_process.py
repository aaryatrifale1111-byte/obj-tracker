"""
Runs a camera in its OWN PROCESS and streams frames to the app.

Why: GenTL producers and Harvesters are native code. If they crash (access
violation) or clash with other DLLs in the app (PyTorch, Qt), a crash inside
this process cannot take the app down: the GUI stays alive, shows the exit code,
and the camera can be restarted. The camera process also never loads PyTorch.

Same interface as the other cameras: connect(), start(), get_frame(), stop().
Frames cross the process boundary through a small queue; if the app is slower
than the camera the extra frames are dropped (oldest first), and get_frame() returns
the newest one.
"""

import importlib
import multiprocessing as mp
import queue
import time


def _child_main(camera_spec, frame_queue, message_queue, stop_event):
    """Entry point of the camera process. camera_spec = (module, class, args)."""
    module_name, class_name, args = camera_spec
    camera = None

    try:
        camera = getattr(importlib.import_module(module_name), class_name)(*args)
        camera.connect()
        camera.start()
        message_queue.put(("connected", getattr(camera, "identity", None)))

        while not stop_event.is_set():
            frame = camera.get_frame()
            if frame is None:
                continue
            try:
                frame_queue.put_nowait(frame)
            except queue.Full:
                # The app is busy: drop the OLDEST frame so the newest gets through.
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    frame_queue.put_nowait(frame)
                except queue.Full:
                    pass

    except BaseException as error:
        message_queue.put(("error", f"{type(error).__name__}: {error}"))

    finally:
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
        message_queue.put(("stopped", None))
        frame_queue.cancel_join_thread()


class ProcessCamera:

    CONNECT_TIMEOUT = 90.0   # seconds to wait for the camera process to connect

    def __init__(self, camera_spec):
        self.camera_spec = camera_spec
        self.identity = None

        self._ctx = mp.get_context("spawn")   # same behaviour as on Windows
        self._process = None
        self._frames = None
        self._messages = None
        self._stop_event = None

    # ------------------------------------------------------------------
    def connect(self):
        self._frames = self._ctx.Queue(maxsize=2)
        self._messages = self._ctx.Queue()
        self._stop_event = self._ctx.Event()

        self._process = self._ctx.Process(
            target=_child_main,
            args=(self.camera_spec, self._frames, self._messages, self._stop_event),
            daemon=True,
        )
        self._process.start()

        deadline = time.perf_counter() + self.CONNECT_TIMEOUT
        while time.perf_counter() < deadline:
            message = self._poll_message(0.2)

            if message is not None:
                kind, value = message
                if kind == "connected":
                    self.identity = value
                    return
                if kind == "error":
                    self.stop()
                    raise RuntimeError(value)

            if not self._process.is_alive():
                message = self._poll_message(0.5)
                if message is not None and message[0] == "error":
                    self.stop()
                    raise RuntimeError(message[1])
                text = self._crash_text("while connecting")
                self.stop()
                raise RuntimeError(text)

        self.stop()
        raise RuntimeError("Timed out waiting for the camera process to connect.")

    def start(self):
        pass  # the camera process already started acquisition

    def get_frame(self, timeout=2.0):
        if self._process is None:
            raise RuntimeError("Camera is not connected.")

        try:
            frame = self._frames.get(timeout=timeout)
        except queue.Empty:
            self._raise_if_child_failed()
            return None

        # Keep only the newest frame.
        while True:
            try:
                frame = self._frames.get_nowait()
            except queue.Empty:
                break

        return frame

    def stop(self):
        if self._stop_event is not None:
            self._stop_event.set()

        process = self._process
        if process is not None:
            deadline = time.perf_counter() + 5.0
            while process.is_alive() and time.perf_counter() < deadline:
                self._drain(self._frames)   # let the child's queue flush and exit
                time.sleep(0.05)
            if process.is_alive():
                process.terminate()
                process.join(2.0)

        for q in (self._frames, self._messages):
            if q is not None:
                try:
                    q.close()
                    q.cancel_join_thread()
                except Exception:
                    pass

        self._process = None
        self._frames = None
        self._messages = None
        self._stop_event = None

    # ------------------------------------------------------------------
    @staticmethod
    def _drain(q):
        if q is None:
            return
        while True:
            try:
                q.get_nowait()
            except Exception:
                break

    def _poll_message(self, timeout):
        try:
            return self._messages.get(timeout=timeout)
        except queue.Empty:
            return None

    def _raise_if_child_failed(self):
        while True:
            message = self._poll_message(0.0)
            if message is None:
                break
            if message[0] == "error":
                raise RuntimeError(message[1])

        if not self._process.is_alive():
            raise RuntimeError(self._crash_text("while streaming"))

    def _crash_text(self, when):
        code = self._process.exitcode
        text = f"The camera process stopped unexpectedly {when}"
        if code is not None:
            text += f" (exit code 0x{code & 0xFFFFFFFF:08X})"
        text += ". "
        if code is not None and (code & 0xFFFFFFFF) == 0xC0000005:
            text += "That is an access violation inside the camera library. "
        text += "See crash_log.txt next to the app. The app itself is still running."
        return text
