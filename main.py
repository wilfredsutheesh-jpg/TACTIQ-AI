
import sys
import cv2

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFileDialog, QSlider
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt, QTimer, QThread, Signal

from detector import PlayerDetector


class DetectionWorker(QThread):
    frame_ready = Signal(object, int)
    finished_processing = Signal()
    error = Signal(str)

    def __init__(self, video_path, start_frame=0):
        super().__init__()
        self.video_path = video_path
        self.start_frame = start_frame
        self.running = True
        self.paused = False
        self.lock = __import__("threading").Lock()

    def run(self):
        cap = cv2.VideoCapture(self.video_path)

        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
            detector = PlayerDetector()
            frame_number = self.start_frame

            while self.running:
                with self.lock:
                    paused = self.paused

                if paused:
                    self.msleep(50)
                    continue

                success, frame = cap.read()

                if not success:
                    break

                processed = detector.detect_frame(frame)
                self.frame_ready.emit(processed, frame_number)

                frame_number += 1

            self.finished_processing.emit()

        except Exception as e:
            self.error.emit(str(e))

        finally:
            cap.release()

    def set_paused(self, value):
        with self.lock:
            self.paused = value

    def stop(self):
        self.running = False


class TactiqAI(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("TACTIQ AI")
        self.setMinimumSize(1100, 700)

        self.video_path = None
        self.cap = None
        self.worker = None

        self.total_frames = 0
        self.fps = 30
        self.duration = 0
        self.current_frame = 0

        self.detection_active = False
        self.detection_paused = False

        self.timer = QTimer()
        self.timer.timeout.connect(self.next_frame)

        self.setStyleSheet("""
            QMainWindow { background: #101820; }
            QLabel { color: #E8EDF0; }
            QPushButton {
                background: #24B47E;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-size: 14px;
            }
            QPushButton:hover { background: #1D9669; }
            QPushButton:disabled { background: #40504C; }
            QSlider::groove:horizontal {
                background: #30404D;
                height: 6px;
            }
            QSlider::handle:horizontal {
                background: #24B47E;
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
        """)

        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(35, 30, 35, 30)
        layout.setSpacing(18)

        title = QLabel("TACTIQ AI")
        title.setStyleSheet("font-size: 30px; font-weight: bold;")

        subtitle = QLabel("FOOTBALL COMPUTER VISION")
        subtitle.setStyleSheet("color: #8796A3;")

        self.preview = QLabel("Import a football video to begin")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(420)
        self.preview.setStyleSheet("""
            background: #182632;
            border: 1px solid #30404D;
            border-radius: 10px;
            color: #8796A3;
            font-size: 17px;
        """)

        self.file_label = QLabel("No video selected")
        self.status_label = QLabel("Status: Ready")

        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, 0)
        self.timeline.sliderMoved.connect(self.seek_video)

        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        controls = QHBoxLayout()

        self.upload_button = QPushButton("Import Video")
        self.upload_button.clicked.connect(self.import_video)

        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)

        self.detect_button = QPushButton("Start Detection")
        self.detect_button.clicked.connect(self.start_detection)

        self.pause_detection_button = QPushButton("Pause Detection")
        self.pause_detection_button.clicked.connect(self.toggle_detection_pause)
        self.pause_detection_button.setEnabled(False)

        self.stop_detection_button = QPushButton("Stop Detection")
        self.stop_detection_button.clicked.connect(self.stop_detection)
        self.stop_detection_button.setEnabled(False)

        controls.addWidget(self.upload_button)
        controls.addWidget(self.play_button)
        controls.addWidget(self.detect_button)
        controls.addWidget(self.pause_detection_button)
        controls.addWidget(self.stop_detection_button)

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.file_label)
        layout.addWidget(self.status_label)
        layout.addWidget(self.timeline)
        layout.addWidget(self.time_label)
        layout.addLayout(controls)

    def import_video(self):
        if self.worker and self.worker.isRunning():
            self.status_label.setText("Stop detection before importing.")
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "Select Football Video", "",
            "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )

        if not path:
            return

        if self.cap:
            self.cap.release()

        self.video_path = path
        self.cap = cv2.VideoCapture(path)

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)

        if not self.fps or self.fps <= 0:
            self.fps = 30

        self.duration = self.total_frames / self.fps
        self.current_frame = 0

        self.timeline.setRange(0, max(0, self.total_frames - 1))
        self.timeline.setValue(0)

        self.file_label.setText("Loaded: " + path.split("/")[-1])
        self.status_label.setText("Status: Video loaded")

        self.show_frame()
        self.update_time(0)

    def toggle_play(self):
        if self.detection_active:
            self.toggle_detection_pause()
            return

        if self.cap is None:
            return

        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("Play")
        else:
            if self.current_frame >= self.total_frames - 1:
                self.seek_video(0)

            self.timer.start(max(1, int(1000 / self.fps)))
            self.play_button.setText("Pause")

    def next_frame(self):
        if self.cap is None:
            return

        success, frame = self.cap.read()

        if not success:
            self.timer.stop()
            self.play_button.setText("Play")
            return

        self.current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self.update_timeline(self.current_frame)
        self.display_frame(frame)
        self.update_time(self.current_frame)

    def show_frame(self):
        if self.cap is None:
            return

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
        success, frame = self.cap.read()

        if success:
            self.display_frame(frame)

    def display_frame(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = frame.shape

        image = QImage(
            frame.data, width, height,
            channels * width,
            QImage.Format.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(image)

        self.preview.setPixmap(
            pixmap.scaled(
                self.preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )

    def update_timeline(self, position):
        self.timeline.blockSignals(True)
        self.timeline.setValue(position)
        self.timeline.blockSignals(False)

    def seek_video(self, position):
        if self.detection_active:
            self.status_label.setText("Stop detection before seeking.")
            self.update_timeline(self.current_frame)
            return

        if self.cap is None:
            return

        was_playing = self.timer.isActive()
        self.timer.stop()

        self.current_frame = position
        self.show_frame()
        self.update_time(position)

        if was_playing:
            self.timer.start(max(1, int(1000 / self.fps)))

    def update_time(self, frame):
        current = frame / self.fps

        def fmt(seconds):
            return f"{int(seconds // 60):02}:{int(seconds % 60):02}"

        self.time_label.setText(
            f"{fmt(current)} / {fmt(self.duration)}"
        )

    def start_detection(self):
        if not self.video_path:
            self.status_label.setText("Import a video first.")
            return

        if self.worker and self.worker.isRunning():
            return

        self.timer.stop()
        self.detection_active = True
        self.detection_paused = False

        self.detect_button.setEnabled(False)
        self.pause_detection_button.setEnabled(True)
        self.stop_detection_button.setEnabled(True)
        self.pause_detection_button.setText("Pause Detection")

        self.status_label.setText("Status: Detecting players...")

        self.worker = DetectionWorker(
            self.video_path, self.current_frame
        )

        self.worker.frame_ready.connect(self.show_detection_frame)
        self.worker.finished_processing.connect(self.detection_finished)
        self.worker.error.connect(self.detection_error)
        self.worker.start()

    def show_detection_frame(self, frame, position):
        self.current_frame = position
        self.display_frame(frame)
        self.update_timeline(position)
        self.update_time(position)

    def toggle_detection_pause(self):
        if not self.worker or not self.worker.isRunning():
            return

        self.detection_paused = not self.detection_paused
        self.worker.set_paused(self.detection_paused)

        if self.detection_paused:
            self.pause_detection_button.setText("Resume Detection")
            self.status_label.setText("Status: Detection paused")
        else:
            self.pause_detection_button.setText("Pause Detection")
            self.status_label.setText("Status: Detecting players...")

    def stop_detection(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()

        self.detection_active = False
        self.detection_paused = False

        self.detect_button.setEnabled(True)
        self.pause_detection_button.setEnabled(False)
        self.stop_detection_button.setEnabled(False)

        self.status_label.setText("Status: Detection stopped")
        self.pause_detection_button.setText("Pause Detection")

        self.show_frame()

    def detection_finished(self):
        self.detection_active = False
        self.detection_paused = False

        self.detect_button.setEnabled(True)
        self.pause_detection_button.setEnabled(False)
        self.stop_detection_button.setEnabled(False)

        self.status_label.setText("Status: Detection completed")

    def detection_error(self, message):
        self.detection_active = False
        self.detect_button.setEnabled(True)
        self.pause_detection_button.setEnabled(False)
        self.stop_detection_button.setEnabled(False)

        self.status_label.setText("Detection error: " + message)

    def closeEvent(self, event):
        self.timer.stop()

        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()

        if self.cap:
            self.cap.release()

        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TactiqAI()
    window.show()
    sys.exit(app.exec())
