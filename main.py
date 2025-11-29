#!/usr/bin/env python3
import sys
import time
import os
import csv
import cv2
import datetime
import traceback
from pathlib import Path
import RPi.GPIO as GPIO
from pyzbar.pyzbar import decode as zbar_decode

# Hardware Imports
try:
    from picamera2 import Picamera2
    from RPLCD.i2c import CharLCD
except ImportError:
    print("[CRITICAL] Libraries missing.")
    sys.exit(1)

# ================= CONFIGURATION =================
I2C_ADDR = 0x27
LCD_COLS = 16
LCD_ROWS = 2
BUZZER_PIN = 18 

BASE_DIR = Path.home() / "attendance_project"
LOG_DIR = BASE_DIR / "logs"
MODEL_PATH = BASE_DIR / "model.yml"
LABELS_PATH = BASE_DIR / "labels.csv"
EYE_CASCADE_PATH = BASE_DIR / "haarcascade_eye.xml"

LOG_DIR.mkdir(parents=True, exist_ok=True)

CONFIDENCE_THRESHOLD = 70  
FACE_TIMEOUT = 15  # Increased time to allow for blinking

# ================= HARDWARE SETUP =================
GPIO.setmode(GPIO.BCM)
GPIO.setup(BUZZER_PIN, GPIO.OUT)

lcd = None
try:
    lcd = CharLCD(i2c_expander="PCF8574", address=I2C_ADDR, port=1, cols=LCD_COLS, rows=LCD_ROWS)
    lcd.clear()
except:
    pass

# ================= UTILITIES =================
def lcd_msg(line1, line2=""):
    print(f"[DISPLAY] {line1} | {line2}")
    if lcd:
        try:
            lcd.clear()
            lcd.write_string(str(line1)[:16])
            lcd.cursor_pos = (1, 0)
            lcd.write_string(str(line2)[:16])
        except:
            pass

def beep(count):
    for _ in range(count):
        GPIO.output(BUZZER_PIN, GPIO.HIGH)
        time.sleep(0.15)
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        time.sleep(0.1)

def is_already_present(name):
    """Check if name is already in today's CSV"""
    today_str = datetime.date.today().isoformat()
    csv_file = LOG_DIR / f"Attendance{today_str}.csv"
    
    if not csv_file.exists():
        return False
        
    try:
        with open(csv_file, "r") as f:
            reader = csv.reader(f)
            next(reader, None) # Skip header
            for row in reader:
                if row and row[0] == name:
                    return True
    except:
        pass
    return False

def log_attendance(name):
    today_str = datetime.date.today().isoformat()
    csv_file = LOG_DIR / f"Attendance{today_str}.csv"
    exists = csv_file.exists()
    
    with open(csv_file, "a", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["Name", "Time", "Status"])
        now_time = datetime.datetime.now().strftime("%H:%M:%S")
        writer.writerow([name, now_time, "PRESENT"])
    print(f"[LOG] Saved {name}")

def load_resources():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        return None, None
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(str(MODEL_PATH))
        labels = {}
        with open(LABELS_PATH, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if row: labels[int(row[0])] = row[1]
        return recognizer, labels
    except:
        return None, None

# ================= MAIN LOOP =================
def main():
    recognizer, label_map = load_resources()
    if not recognizer:
        lcd_msg("Error", "Train Model!")
        return

    # Load Cascades
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye_cascade = cv2.CascadeClassifier(str(EYE_CASCADE_PATH))
    
    if eye_cascade.empty():
        print("[WARNING] Eye cascade missing. Anti-spoofing disabled.")
        print("Run: wget https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml")

    # Init Camera
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(main={"size": (640, 480), "format": "XBGR8888"})
    picam2.configure(config)
    picam2.start()

    try:
        while True:
            # --- PHASE 1: SCAN QR ---
            lcd_msg("Scan QR Code", "")
            qr_data = None
            
            while qr_data is None:
                frame = picam2.capture_array()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                decoded_objs = zbar_decode(frame)
                for obj in decoded_objs:
                    text = obj.data.decode("utf-8").strip()
                    if text: qr_data = text; break
                time.sleep(0.05)

            # VALIDATE QR & DUPLICATE CHECK
            if qr_data not in label_map.values():
                lcd_msg("Unknown Student", "")
                beep(3)
                time.sleep(2)
                continue

            if is_already_present(qr_data):
                lcd_msg("Already Recorded", qr_data)
                # Ensure buzzer provides feedback for duplicate entry
                beep(2) 
                time.sleep(2)
                continue

            lcd_msg("Welcome", qr_data)
            beep(1)
            time.sleep(1)

            # --- PHASE 2: FACE + LIVENESS (BLINK) ---
            lcd_msg("Look at Cam", "Please Blink")
            start_time = time.time()
            
            # Anti-spoofing flags
            eyes_detected_history = [] # True/False buffer
            blink_confirmed = False
            face_verified = False
            
            while (time.time() - start_time) < FACE_TIMEOUT:
                frame = picam2.capture_array()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                faces = face_cascade.detectMultiScale(gray, 1.1, 5)
                
                for (x, y, w, h) in faces:
                    roi_gray = gray[y:y+h, x:x+w]
                    
                    # 1. CHECK IDENTITY (LBPH)
                    try:
                        id_, conf = recognizer.predict(cv2.resize(roi_gray, (200, 200)))
                        pred_name = label_map.get(id_, "Unknown")
                        
                        if pred_name == qr_data and conf < CONFIDENCE_THRESHOLD:
                            face_verified = True
                    except:
                        pass

                    # 2. CHECK LIVENESS (Blink Detection)
                    # We detect eyes within the face region
                    eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 4)
                    
                    has_eyes = len(eyes) >= 1
                    eyes_detected_history.append(has_eyes)
                    
                    # Keep only last 10 frames
                    if len(eyes_detected_history) > 10:
                        eyes_detected_history.pop(0)

                    # LOGIC: A blink is Eyes Visible -> Eyes Gone (Blink) -> Eyes Visible
                    # A photo is Eyes Visible -> Eyes Visible -> Eyes Visible
                    if len(eyes_detected_history) == 10:
                        # If we saw eyes, then lost them, then saw them again = BLINK
                        if True in eyes_detected_history[:3] and False in eyes_detected_history[4:7] and True in eyes_detected_history[8:]:
                            blink_confirmed = True
                            print("[LIVENESS] Blink Detected! Real Human.")
                    
                    # For debugging
                    print(f"Face: {face_verified} | Blink: {blink_confirmed} | Eyes: {has_eyes}")

                    if face_verified and blink_confirmed:
                        break
                
                if face_verified and blink_confirmed:
                    break
            
            # FINAL JUDGMENT
            if face_verified and blink_confirmed:
                lcd_msg("Attendance", "Recorded")
                log_attendance(qr_data)
                beep(1)
            elif face_verified and not blink_confirmed:
                lcd_msg("Spoof Detect", "No Blink Found")
                beep(3)
            else:
                lcd_msg("Face Rec Failed", "")
                beep(3)
            
            time.sleep(2)

    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        picam2.stop()
        GPIO.cleanup()
        if lcd: lcd.close()

if __name__ == "__main__":
    main()