import cv2
import numpy as np
import os
import time
import threading

class ThreadedCamera:
    """
    Asynchronous Threaded Video Capture engine.
    Continuously grabs latest frames in a dedicated thread to eliminate frame buffer lag
    and deliver maximum real-time FPS throughput.
    """
    def __init__(self, source=0):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        # Optimize camera buffer size
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()
        
        if self.ret and self.frame is not None:
            self.thread = threading.Thread(target=self.update, args=(), daemon=True)
            self.thread.start()

    def update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                break
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def isOpened(self):
        return self.cap.isOpened() and self.ret

    def release(self):
        self.stopped = True
        if hasattr(self, 'thread') and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()

def check_camera_availability(source=0):
    """
    Tests if a video source (index or path) can be opened.
    Returns (is_available, cap_object)
    """
    try:
        if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
            cam_idx = int(source)
            t_cam = ThreadedCamera(cam_idx)
            if t_cam.isOpened():
                return True, t_cam
            t_cam.release()
        else:
            cap = cv2.VideoCapture(source)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    return True, cap
            cap.release()
    except Exception as e:
        print(f"[Utils] Error opening source {source}: {e}")
    return False, None

class SyntheticVideoSource:
    """
    Generates a realistic synthetic test video stream with moving shapes 
    (circles, rectangles, text) when no webcam is detected.
    """
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.frame_count = 0

    def read(self):
        self.frame_count += 1
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Soft dark desk background
        for y in range(self.height):
            frame[y, :, 0] = int(35 + 15 * (y / self.height))
            frame[y, :, 1] = int(25 + 10 * (y / self.height))
            frame[y, :, 2] = int(25 + 10 * (y / self.height))
            
        t = self.frame_count * 0.04

        # Object 1: Person (moving on left)
        px = int(80 + 30 * np.sin(t))
        py = 120
        cv2.rectangle(frame, (px, py + 40), (px + 90, py + 220), (180, 140, 100), -1) # torso
        cv2.circle(frame, (px + 45, py + 20), 25, (210, 180, 150), -1) # head
        cv2.putText(frame, "PERSON", (px + 10, py + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)

        # Object 2: Water Bottle (cylindrical shape)
        bx = int(250 + 15 * np.cos(t * 1.5))
        by = 220
        cv2.rectangle(frame, (bx + 12, by - 20), (bx + 38, by), (200, 200, 200), -1) # cap
        cv2.rectangle(frame, (bx, by), (bx + 50, by + 130), (220, 150, 50), -1) # bottle body
        cv2.putText(frame, "BOTTLE", (bx + 2, by + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Object 3: Book (rectangular hardbound)
        bkx = int(340 + 20 * np.sin(t * 0.8))
        bky = 260
        cv2.rectangle(frame, (bkx, bky), (bkx + 130, bky + 90), (40, 50, 200), -1) # cover
        cv2.rectangle(frame, (bkx + 5, bky + 5), (bkx + 125, bky + 85), (230, 230, 230), -1) # pages
        cv2.putText(frame, "BOOK", (bkx + 35, bky + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 50, 200), 2)

        # Object 4: Laptop (opened screen + keyboard)
        lx = 180
        ly = 320
        cv2.rectangle(frame, (lx, ly - 70), (lx + 120, ly), (100, 100, 100), -1) # screen
        cv2.rectangle(frame, (lx + 8, ly - 62), (lx + 112, ly - 8), (220, 220, 220), -1) # display area
        cv2.rectangle(frame, (lx - 10, ly), (lx + 130, ly + 15), (70, 70, 70), -1) # keyboard base
        cv2.putText(frame, "LAPTOP", (lx + 25, ly - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)

        # Object 5: Cell Phone
        cx = int(500 + 10 * np.sin(t))
        cy = 280
        cv2.rectangle(frame, (cx, cy), (cx + 45, cy + 85), (20, 20, 20), -1)
        cv2.rectangle(frame, (cx + 3, cy + 5), (cx + 42, cy + 80), (180, 220, 255), -1)
        cv2.putText(frame, "PHONE", (cx + 5, cy + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

        # Info overlay
        cv2.putText(
            frame,
            "DEMO MODE: Desk Multi-Object Test Feed",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )
        return True, frame

    def release(self):
        pass

    def isOpened(self):
        return True

def ensure_dir(path):
    """Ensures a directory exists."""
    if not os.path.exists(path):
        os.makedirs(path)
    return path
