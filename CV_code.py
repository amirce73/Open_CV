import cv2
import numpy as np
import urllib.request
import os
import time
from collections import deque


class AdvancedVisionToolkit:
    def __init__(self):    
        self.cap = None        
        for i in range(3):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if os.name == 'nt' else cv2.VideoCapture(i)
            if not cap.isOpened():
                cap = cv2.VideoCapture(i)

            if cap.isOpened():
                self.cap = cap
                print(f"دوربین با موفقیت در ایندکس {i} شناسایی شد.")
                break

        if self.cap is None or not self.cap.isOpened():
            raise Exception("دوربین پیدا نشد! لطفا بررسی کنید: ۱. دوربین وصل باشد. ۲. برنامه دیگری از آن استفاده نکند. ۳. دسترسی دوربین در تنظیمات حریم خصوصی (Privacy) ویندوز باز باشد.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.mode = 1
        
        self.prev_time = 0
        
        self.static_back = None

        self.canvas = None
        self.prev_point = None
        self.paint_color = (255, 0, 0)
        self.blue_lower = np.array([100, 150, 0], np.uint8)
        self.blue_upper = np.array([140, 255, 255], np.uint8)
        
        self.cloak_background = None
        
        self.face_cascade = self._load_face_cascade()

    def _load_face_cascade(self):
        cascade_filename = 'haarcascade_frontalface_default.xml'
        if not os.path.exists(cascade_filename):
            print("در حال دانلود مدل تشخیص چهره... لطفا صبر کنید.")
            url = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'
            urllib.request.urlretrieve(url, cascade_filename)
            print("مدل با موفقیت دانلود شد!")
        return cv2.CascadeClassifier(cascade_filename)

    def process_motion_detection(self, frame, gray):
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.static_back is None:
            self.static_back = gray
            return frame

        diff_frame = cv2.absdiff(self.static_back, gray)

        thresh_frame = cv2.threshold(diff_frame, 30, 255, cv2.THRESH_BINARY)[1]
        thresh_frame = cv2.dilate(thresh_frame, None, iterations=2)

        cnts, _ = cv2.findContours(thresh_frame.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_detected = False
        for contour in cnts:
            if cv2.contourArea(contour) < 1000:
                continue
            motion_detected = True
            (x, y, w, h) = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

        status_color = (0, 0, 255) if motion_detected else (0, 255, 0)
        status_text = "MOTION DETECTED!" if motion_detected else "SECURE"
        cv2.putText(frame, f"Status: {status_text}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

        return frame

    def process_virtual_painter(self, frame):
        if self.canvas is None:
            self.canvas = np.zeros_like(frame)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.blue_lower, self.blue_upper)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        cnts, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        center = None

        if len(cnts) > 0:
            c = max(cnts, key=cv2.contourArea)
            ((x, y), radius) = cv2.minEnclosingCircle(c)
            M = cv2.moments(c)
            if M["m00"] > 0:
                center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

            if radius > 10:
                cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 255), 2)
                cv2.circle(frame, center, 5, self.paint_color, -1)

                if self.prev_point is not None:
                    cv2.line(self.canvas, self.prev_point, center, self.paint_color, 8, cv2.LINE_AA)
                self.prev_point = center
        else:
            self.prev_point = None

        gray_canvas = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask_canvas = cv2.threshold(gray_canvas, 1, 255, cv2.THRESH_BINARY_INV)
        frame_bg = cv2.bitwise_and(frame, frame, mask=mask_canvas)
        frame = cv2.bitwise_or(frame_bg, self.canvas)

        color_name = "Blue" if self.paint_color == (255, 0, 0) else "Red" if self.paint_color == (0, 0, 255) else "Green" if self.paint_color == (0, 255, 0) else "Yellow"
        cv2.putText(frame, f"Color: {color_name} (Keys: R, G, B, Y)", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.paint_color, 2)
        return frame

    def process_invisibility_cloak(self, frame):
        if self.cloak_background is None:
            cv2.putText(frame, "Press 'S' to save background first!", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return frame

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.blue_lower, self.blue_upper)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8), iterations=1)

        mask_inv = cv2.bitwise_not(mask)

        res1 = cv2.bitwise_and(frame, frame, mask=mask_inv)
        res2 = cv2.bitwise_and(self.cloak_background, self.cloak_background, mask=mask)

        final_output = cv2.add(res1, res2)
        cv2.putText(final_output, "Invisibility Active!", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return final_output

    def process_color_pop(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.blue_lower, self.blue_upper)

        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        mask_inv = cv2.bitwise_not(mask)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        res1 = cv2.bitwise_and(frame, frame, mask=mask)
        res2 = cv2.bitwise_and(gray_bgr, gray_bgr, mask=mask_inv)

        final_output = cv2.add(res1, res2)
        cv2.putText(final_output, "Cinematic Color Pop", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
        return final_output

    def process_face_detection(self, frame, gray):
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 200, 0), 3)
            cv2.putText(frame, "Face", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

        cv2.putText(frame, f"Faces Detected: {len(faces)}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 0), 2)
        return frame

    def process_live_sketch(self, frame, gray):
        img_gray_blur = cv2.GaussianBlur(gray, (21, 21), 0, 0)
        edges = cv2.Canny(img_gray_blur, 10, 70)
        ret, mask = cv2.threshold(edges, 70, 255, cv2.THRESH_BINARY_INV)
        sketch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        return sketch

    def draw_ui(self, frame):
        curr_time = time.time()
        fps = 1 / (curr_time - self.prev_time) if self.prev_time != 0 else 0
        self.prev_time = curr_time

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)

        mode_names = {
            1: "Motion Security",
            2: "Virtual Painter",
            3: "Face Detection",
            4: "Live Sketch",
            5: "Invisibility Cloak",
            6: "Color Pop"
        }

        current_mode_text = f"ACTIVE MODE: {mode_names.get(self.mode)} | FPS: {int(fps)}"
        cv2.putText(frame, current_mode_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        help_text = "Modes: [1-6] | Painter: R,G,B,Y | Cloak: S(Save BG) | C(Clear) | Q(Quit)"
        cv2.rectangle(frame, (0, frame.shape[0] - 40), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
        cv2.putText(frame, help_text, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return frame

    def run(self):
        print("سیستم با موفقیت راه‌اندازی شد.")
        print("برای خروج کلید 'Q' را فشار دهید.")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("خطا در خواندن فریم از دوربین!")
                break

            frame = cv2.flip(frame, 1)

            display_frame = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if self.mode == 1:
                display_frame = self.process_motion_detection(display_frame, gray)
            elif self.mode == 2:
                display_frame = self.process_virtual_painter(display_frame)
            elif self.mode == 3:
                display_frame = self.process_face_detection(display_frame, gray)
            elif self.mode == 4:
                display_frame = self.process_live_sketch(display_frame, gray)
            elif self.mode == 5:
                display_frame = self.process_invisibility_cloak(display_frame)
            elif self.mode == 6:
                display_frame = self.process_color_pop(display_frame)

            display_frame = self.draw_ui(display_frame)

            cv2.imshow("Advanced Vision Toolkit - Portfolio", display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q'):
                break
            elif key in [ord(str(i)) for i in range(1, 7)]:
                self.mode = int(chr(key))
                self.static_back = None
            elif key == ord('c') or key == ord('C'):
                if self.canvas is not None:
                    self.canvas = np.zeros_like(frame)
            elif key == ord('s') or key == ord('S'):
                self.cloak_background = frame.copy()
                print("پس‌زمینه ذخیره شد!")
            elif key == ord('r') or key == ord('R'):
                self.paint_color = (0, 0, 255)
            elif key == ord('g') or key == ord('G'):
                self.paint_color = (0, 255, 0)
            elif key == ord('b') or key == ord('B'):
                self.paint_color = (255, 0, 0)
            elif key == ord('y') or key == ord('Y'):
                self.paint_color = (0, 255, 255)

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        app = AdvancedVisionToolkit()
        app.run()
    except Exception as e:
        print(f"خطایی رخ داد: {e}")