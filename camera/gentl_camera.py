import os
import tempfile

import numpy as np

from harvesters.core import Harvester

from camera.gentl_formats import convert_frame


def _log(message):
    # flush=True so the LAST line before a hard crash is still visible.
    print(f"[GenTL] {message}", flush=True)


def _field(obj, name):
    try:
        return getattr(obj, name)
    except Exception:
        return "?"


class GenTLCamera:
    """
    Camera source using a GenTL producer (e.g. Critical Link GenTL.dll)
    through Harvesters. Interface: connect(), start(), get_frame(), stop().

    get_frame() returns a 2-D uint8 image for mono cameras, or a 3-channel BGR
    uint8 image for color cameras, or None if no frame arrived within the
    timeout (the caller just tries again).

    Environment switches (optional):
      SPACECRAFT_PIXEL_FORMAT=Mono8   ask the camera for this PixelFormat
      SPACECRAFT_ALLOW_SIMULATOR=1    allow a simulated producer on purpose
    """

    NUM_BUFFERS = 4          # Critical Link: keep <= 5 for large (>16 MiB) images
    MAX_TIMEOUTS = 5         # consecutive fetch timeouts before giving up

    def __init__(self, gentl_dll):
        self.gentl_dll = gentl_dll
        self.harvester = None
        self.acquirer = None
        self.running = False
        self.dll_directory = None
        self.identity = None

        self._timeouts = 0
        self._first_frame_logged = False

    # ------------------------------------------------------------------
    def connect(self):
        if not os.path.isfile(self.gentl_dll):
            raise FileNotFoundError(f"GenTL producer not found: {self.gentl_dll}")

        simulator = os.environ.get("SIMCAM_XML_FILE")
        if simulator and os.environ.get("SPACECRAFT_ALLOW_SIMULATOR") != "1":
            raise RuntimeError(
                "SIMCAM_XML_FILE is set, so the GenTL producer may be showing a "
                "SIMULATED camera instead of the real one. Clear it "
                "(Command Prompt: set SIMCAM_XML_FILE=) and start again, or set "
                "SPACECRAFT_ALLOW_SIMULATOR=1 to use the simulator on purpose."
            )

        dll_folder = os.path.dirname(self.gentl_dll)
        os.environ["PATH"] = dll_folder + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            self.dll_directory = os.add_dll_directory(dll_folder)

        # Avoids a permission error when Harvesters writes its XML cache.
        os.environ.setdefault("HARVESTERS_XML_FILE_DIR", tempfile.gettempdir())

        _log(f"loading producer: {self.gentl_dll}")
        self.harvester = Harvester()
        self.harvester.add_file(self.gentl_dll)
        self.harvester.update()

        devices = self.harvester.device_info_list
        if not devices:
            raise RuntimeError(
                "No GenTL cameras detected. Check cable and power, close the "
                "GenTL Viewer (only one program can use the camera), and make "
                "sure the camera drivers are installed."
            )

        _log(f"{len(devices)} device(s) reported:")
        for index, device in enumerate(devices):
            _log(
                f"  [{index}] vendor={_field(device, 'vendor')} "
                f"model={_field(device, 'model')} "
                f"serial={_field(device, 'serial_number')} "
                f"transport={_field(device, 'tl_type')}"
            )

        first = devices[0]
        self.identity = (
            f"{_field(first, 'model')} (serial {_field(first, 'serial_number')})"
        )

        _log("creating image acquirer for device 0")
        self.acquirer = self.harvester.create(0)

        try:
            self.acquirer.num_buffers = self.NUM_BUFFERS
        except Exception as error:
            _log(f"could not set num_buffers: {error}")

        node_map = self.acquirer.remote_device.node_map

        wanted = os.environ.get("SPACECRAFT_PIXEL_FORMAT")
        if wanted:
            try:
                node_map.PixelFormat.value = wanted
                _log(f"PixelFormat set to {wanted}")
            except Exception as error:
                _log(f"could not set PixelFormat '{wanted}': {error}")

        for name in ("PixelFormat", "Width", "Height", "AcquisitionFrameRate"):
            try:
                _log(f"  {name} = {getattr(node_map, name).value}")
            except Exception:
                _log(f"  {name} = <not available>")

        return devices

    def start(self):
        if self.acquirer is None:
            raise RuntimeError("Camera is not connected.")

        _log("starting acquisition")
        self.acquirer.start()
        self.running = True
        _log("acquisition started")

    # ------------------------------------------------------------------
    def get_frame(self, timeout=2.0):
        if not self.running:
            raise RuntimeError("Camera is not streaming.")

        try:
            with self.acquirer.fetch(timeout=timeout) as buffer:
                component = buffer.payload.components[0]

                width = int(component.width)
                height = int(component.height)
                fmt = str(component.data_format)
                channels = int(component.num_components_per_pixel)

                # convert_frame returns a copy: the buffer is recycled as soon
                # as this 'with' block ends.
                frame = convert_frame(
                    np.asarray(component.data), width, height, channels, fmt
                )

        except Exception as error:
            if "Timeout" in type(error).__name__:
                self._timeouts += 1
                if self._timeouts >= self.MAX_TIMEOUTS:
                    raise RuntimeError(
                        f"No frame received for {self._timeouts * timeout:.0f} s. "
                        "Is the camera streaming and the cable connected?"
                    )
                return None
            raise

        self._timeouts = 0

        if not self._first_frame_logged:
            self._first_frame_logged = True
            _log(
                f"first frame: format={fmt} sensor={width}x{height} "
                f"output shape={frame.shape} dtype={frame.dtype} "
                f"pixel range={int(frame.min())}..{int(frame.max())}"
            )

        return frame

    # ------------------------------------------------------------------
    def stop(self):
        self.running = False

        if self.acquirer is not None:
            try:
                self.acquirer.stop()
            except Exception:
                pass
            try:
                self.acquirer.destroy()
            except Exception:
                pass
            self.acquirer = None

        if self.harvester is not None:
            try:
                self.harvester.reset()
            except Exception:
                pass
            self.harvester = None

        if self.dll_directory is not None:
            try:
                self.dll_directory.close()
            except Exception:
                pass
            self.dll_directory = None

        _log("camera disconnected")
