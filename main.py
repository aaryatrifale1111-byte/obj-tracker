import os
import sys
import time

import numpy as np


def _enable_crash_log():
    """
    If the app dies in native code (a hard Windows crash), write the Python
    stack of every thread to crash_log.txt next to the app, so it can be read
    afterwards. Falls back to the temp folder if the app folder is read-only.
    """
    import faulthandler
    import tempfile

    base = (
        os.path.dirname(sys.executable)
        if getattr(sys, "frozen", False)
        else os.path.dirname(os.path.abspath(__file__))
    )
    for folder in (base, tempfile.gettempdir()):
        try:
            stream = open(os.path.join(folder, "crash_log.txt"), "a", buffering=1)
            faulthandler.enable(file=stream, all_threads=True)
            stream.write(f"\n--- started {time.ctime()} (pid {os.getpid()}) ---\n")
            return stream
        except OSError:
            continue
    return None


_CRASH_LOG = _enable_crash_log()  # keep a reference so the file stays open

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QMessageBox,
    QComboBox,
    QCheckBox,
    QSpinBox,
    QGroupBox,
    QLineEdit,
    QSizePolicy,
)
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import Qt, QTimer

from app_paths import YOLO_WEIGHTS, SAM2_CHECKPOINT, SAM2_CONFIG
from camera.frame_buffer import FrameBuffer
from camera.camera_worker import CameraWorker
from processing.inference_worker import InferenceWorker
from processing.tracking_publisher import (
    TrackingPublisher, DEFAULT_HOST, DEFAULT_PORT,
)


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("YOLO + SAM2 Object Detection and Tracking")
        self.resize(1200, 760)

        self.gentl_file = None
        self.video_file = None

        self.frame_buffer = None
        self.camera_worker = None
        self.inference_worker = None
        self._session = {}
        self._stopping = False
        self._error_active = False

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # Compact layout: fits a 1366x768 laptop screen (all controls in 4
        # rows above the picture, statistics in 2 rows below it).

        # ---- Row 1: source ------------------------------------------
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Camera source:"))
        self.source_selector = QComboBox()
        self.source_selector.addItem("Laptop Webcam", "webcam")
        self.source_selector.addItem("Video file (test)", "video")
        self.source_selector.addItem("CMV-12K Industrial Camera (GenTL)", "gentl")
        self.source_selector.currentIndexChanged.connect(self.refresh_controls)
        source_row.addWidget(self.source_selector, 1)
        layout.addLayout(source_row)

        # ---- Row 2: GenTL producer and video file -------------------
        files_row = QHBoxLayout()
        self.select_gentl_button = QPushButton("Select GenTL Producer")
        self.select_gentl_button.clicked.connect(self.select_gentl_file)
        self.gentl_label = QLabel("GenTL producer: Not selected")
        self.select_video_button = QPushButton("Select Video File")
        self.select_video_button.clicked.connect(self.select_video_file)
        self.video_label = QLabel("Video file: Not selected")
        for label in (self.gentl_label, self.video_label):
            # long paths must not widen the window
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        files_row.addWidget(self.select_gentl_button)
        files_row.addWidget(self.gentl_label, 1)
        files_row.addSpacing(12)
        files_row.addWidget(self.select_video_button)
        files_row.addWidget(self.video_label, 1)
        layout.addLayout(files_row)

        # ---- Row 3: processing options + tracking data sender -------
        options = QHBoxLayout()

        options.addWidget(QLabel("Device:"))
        self.device_selector = QComboBox()
        self.device_selector.addItem("Auto", "auto")
        self.device_selector.addItem("CPU", "cpu")
        self.device_selector.addItem("GPU (CUDA)", "gpu")
        options.addWidget(self.device_selector)

        options.addWidget(QLabel("YOLO every N frames:"))
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 30)
        self.interval_spin.setValue(5)
        options.addWidget(self.interval_spin)

        self.tracking_checkbox = QCheckBox("YOLO + SAM2 tracking")
        self.tracking_checkbox.setChecked(True)
        options.addWidget(self.tracking_checkbox)

        options.addStretch(1)
        layout.addLayout(options)

        # ---- Row 4: tracking data sender (piezo app) ----------------
        # Off by default. The toggle works live; IP/port apply on Start.
        self.publisher = TrackingPublisher(DEFAULT_HOST, DEFAULT_PORT, enabled=False)
        sender = QHBoxLayout()
        self.send_checkbox = QCheckBox("Send tracking data to piezo app")
        self.send_checkbox.setChecked(False)
        self.send_checkbox.toggled.connect(self.on_send_toggled)
        sender.addWidget(self.send_checkbox)
        sender.addWidget(QLabel("IP:"))
        self.send_host = QLineEdit(DEFAULT_HOST)
        self.send_host.setMaximumWidth(120)
        sender.addWidget(self.send_host)
        sender.addWidget(QLabel("Port:"))
        self.send_port = QSpinBox()
        self.send_port.setRange(1, 65535)
        self.send_port.setValue(DEFAULT_PORT)
        sender.addWidget(self.send_port)
        sender.addStretch(1)
        layout.addLayout(sender)

        # ---- Preview -----------------------------------------------
        self.preview = QLabel("Live view will appear here")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Small minimum so the whole window fits on a 768-pixel-high screen;
        # the picture grows with the window.
        self.preview.setMinimumSize(320, 180)
        self.preview.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )
        self.preview.setStyleSheet("background-color: #202020; color: white;")
        layout.addWidget(self.preview, 1)

        # ---- Buttons -----------------------------------------------
        buttons = QHBoxLayout()

        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self.start_processing)

        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_processing)

        self.reset_button = QPushButton("Reset Tracking")
        self.reset_button.clicked.connect(self.reset_tracking)

        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.reset_button)
        layout.addLayout(buttons)

        # ---- Status (+ inference device) and statistics ------------
        status_row = QHBoxLayout()
        self.status_label = QLabel("Status: Not connected")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.cuda_label = QLabel("Inference device: chosen when tracking starts")
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.cuda_label)
        layout.addLayout(status_row)

        box = QGroupBox("Live statistics")
        grid = QGridLayout(box)
        grid.setVerticalSpacing(2)

        self.stat_labels = {}
        fields = [
            ("capture_fps", "Camera FPS"),
            ("processed_fps", "Processed FPS"),
            ("latency", "Frame latency (ms)"),
            ("dropped", "Dropped frames"),
            ("device", "Device"),
            ("yolo", "YOLO (ms)"),
            ("sam", "SAM2 (ms)"),
            ("total", "Pipeline total (ms)"),
            ("objects", "Active objects"),
        ]
        per_row = 5
        for i, (key, title) in enumerate(fields):
            row, col = divmod(i, per_row)
            grid.addWidget(QLabel(title + ":"), row, col * 2)
            value = QLabel("-")
            value.setStyleSheet("font-weight: bold;")
            grid.addWidget(value, row, col * 2 + 1)
            self.stat_labels[key] = value

        layout.addWidget(box)

        self.refresh_controls()

    # ------------------------------------------------------------------
    # Source selection
    # ------------------------------------------------------------------
    def select_gentl_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select GenTL Producer",
            "",
            "GenTL files (*.cti *.dll);;All files (*)",
        )
        if path:
            self.gentl_file = path
            self.gentl_label.setText(f"GenTL producer: {path}")

    def select_video_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)",
        )
        if path:
            self.video_file = path
            self.video_label.setText(f"Video file: {path}")

    def is_running(self):
        return any(
            worker is not None and worker.isRunning()
            for worker in (self.camera_worker, self.inference_worker)
        )

    def refresh_controls(self):
        running = self.is_running()
        source = self.source_selector.currentData()

        self.source_selector.setEnabled(not running)
        self.select_gentl_button.setEnabled(not running and source == "gentl")
        self.select_video_button.setEnabled(not running and source == "video")
        self.device_selector.setEnabled(not running)
        self.interval_spin.setEnabled(not running)
        self.tracking_checkbox.setEnabled(not running)
        self.send_host.setEnabled(not running)
        self.send_port.setEnabled(not running)

        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running and not self._stopping)
        self.reset_button.setEnabled(running)

    # ------------------------------------------------------------------
    # Start / stop
    # ------------------------------------------------------------------
    def start_processing(self):
        if self.is_running():
            return

        source = self.source_selector.currentData()
        tracking = self.tracking_checkbox.isChecked()

        if source == "gentl" and not self.gentl_file:
            QMessageBox.warning(
                self, "GenTL File Required",
                "Please select the GenTL producer file first.",
            )
            return

        if source == "video" and not self.video_file:
            QMessageBox.warning(
                self, "Video File Required", "Please select a video file first."
            )
            return

        if tracking:
            for path in (YOLO_WEIGHTS, SAM2_CHECKPOINT):
                if not os.path.exists(path):
                    QMessageBox.critical(
                        self, "Model file missing", f"Not found:\n{path}"
                    )
                    return

        self._stopping = False
        self._error_active = False
        self._session = {"source": source}

        self.frame_buffer = FrameBuffer()
        self.camera_worker = None

        # Apply the sender's IP/port for this run (fresh socket).
        self.publisher.close()
        self.publisher.host = self.send_host.text().strip() or DEFAULT_HOST
        self.publisher.port = self.send_port.value()

        self.inference_worker = InferenceWorker(
            frame_buffer=self.frame_buffer,
            tracking_enabled=tracking,
            device_mode=self.device_selector.currentData(),
            yolo_interval=self.interval_spin.value(),
            yolo_weights=YOLO_WEIGHTS,
            sam2_checkpoint=SAM2_CHECKPOINT,
            sam2_config=SAM2_CONFIG,
            publisher=self.publisher,
        )
        self.inference_worker.status_changed.connect(self.update_status)
        self.inference_worker.error_occurred.connect(self.show_error)
        self.inference_worker.models_ready.connect(self.on_models_ready)
        self.inference_worker.result_ready.connect(self.display_result)
        self.inference_worker.finished.connect(self.on_worker_finished)

        for label in self.stat_labels.values():
            label.setText("-")

        self.preview.setText(
            "Loading models..." if tracking else "Starting..."
        )
        self.inference_worker.start()
        self.refresh_controls()

    def on_models_ready(self, device_name):
        """Models are loaded: only now start the camera, so no stale frames pile up."""
        if self._stopping:
            return

        self.stat_labels["device"].setText(device_name)
        self.cuda_label.setText(f"Inference device: {device_name}")
        self.preview.setText("Connecting to camera...")

        self.camera_worker = CameraWorker(
            camera_type=self._session["source"],
            frame_buffer=self.frame_buffer,
            gentl_file=self.gentl_file,
            video_path=self.video_file,
        )
        self.camera_worker.status_changed.connect(self.update_status)
        self.camera_worker.error_occurred.connect(self.show_error)
        self.camera_worker.fps_updated.connect(self.update_capture_fps)
        self.camera_worker.finished.connect(self.on_worker_finished)
        self.camera_worker.start()
        self.refresh_controls()

    def stop_processing(self):
        if not self.is_running():
            return

        self._stopping = True
        self.status_label.setText("Status: Stopping...")

        for worker in (self.camera_worker, self.inference_worker):
            if worker is not None and worker.isRunning():
                worker.request_stop()

        self.refresh_controls()

    def reset_tracking(self):
        if self.inference_worker is not None and self.inference_worker.isRunning():
            self.inference_worker.request_reset()

    def on_worker_finished(self):
        if self.is_running():
            return

        self._stopping = False
        self.preview.setPixmap(QPixmap())
        self.preview.setText("Live view will appear here")
        self.stat_labels["capture_fps"].setText("-")
        self.refresh_controls()

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    def display_result(self, frame, stats):
        frame = np.ascontiguousarray(frame)

        if frame.ndim != 3 or frame.shape[2] != 3:
            return

        height, width, _ = frame.shape
        image = QImage(
            frame.data, width, height, frame.strides[0],
            QImage.Format.Format_BGR888,
        )
        pixmap = QPixmap.fromImage(image.copy())

        self.preview.setPixmap(
            pixmap.scaled(
                self.preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        )

        labels = self.stat_labels
        labels["processed_fps"].setText(f"{stats['processed_fps']:.1f}")
        labels["latency"].setText(f"{stats['latency_ms']:.0f}")
        labels["dropped"].setText(str(stats["dropped"]))
        labels["yolo"].setText(f"{stats['yolo_ms']:.0f}")
        labels["sam"].setText(f"{stats['sam_ms']:.0f}")
        labels["total"].setText(f"{stats['total_ms']:.0f}")
        labels["device"].setText(stats["device"])

        ids = stats["active_ids"]
        text = f"{len(ids)}"
        if ids:
            text += "  (IDs " + ", ".join(str(i) for i in ids) + ")"
        if stats["lost_ids"]:
            text += "  lost: " + ", ".join(str(i) for i in stats["lost_ids"])
        labels["objects"].setText(text)

    def update_status(self, message):
        self.status_label.setText(f"Status: {message}")

    def update_capture_fps(self, fps):
        self.stat_labels["capture_fps"].setText(f"{fps:.1f}")

    def show_error(self, error):
        if self._error_active:
            return
        self._error_active = True

        self.status_label.setText("Status: Error")
        self.stop_processing()

        QMessageBox.critical(self, "Error", str(error))

    # ------------------------------------------------------------------
    def closeEvent(self, event):
        for worker in (self.camera_worker, self.inference_worker):
            if worker is not None and worker.isRunning():
                worker.request_stop()

        for worker in (self.camera_worker, self.inference_worker):
            if worker is not None:
                worker.wait(15000)

        self.publisher.close()
        event.accept()

    def on_send_toggled(self, checked):
        """Turn the tracking-data sender on/off (works while running)."""
        self.publisher.enabled = checked


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()  # needed for PyInstaller on Windows

    if "--gentl-diagnose" in sys.argv:
        # Lists the real GenTL devices and measures acquisition, no GUI/models.
        # Extra arguments are passed on, e.g.:
        #   SpacecraftTracker.exe --gentl-diagnose --cti "C:\\path\\GenTL.dll"
        import gentl_diagnose

        index = sys.argv.index("--gentl-diagnose")
        sys.argv = ["gentl_diagnose"] + sys.argv[index + 1:]
        sys.exit(gentl_diagnose.main())

    if "--selftest" in sys.argv:
        # Headless check used to verify a packaged build: loads the models and
        # runs a few frames, then exits. Optional argument: a video file.
        import selftest

        index = sys.argv.index("--selftest")
        video = sys.argv[index + 1] if len(sys.argv) > index + 1 else None
        sys.exit(selftest.run(video))

    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
