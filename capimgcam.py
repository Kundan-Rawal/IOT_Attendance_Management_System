from picamera2 import Picamera2
import cv2
import os
import time
from pathlib import Path

# Config
BASE_FACES_DIR = Path.home() / "attendance_project" / "faces"
CAM_SIZE = (640, 480)

# Init camera
print("Initializing Camera...")
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": CAM_SIZE})
picam2.configure(config)
picam2.start()

try:
    name = input("Enter person name: ").strip()
    if not name:
        print("Name empty. Exiting.")
        raise SystemExit(0)

    # Prepare folder
    person_dir = BASE_FACES_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)
    print(f"Images will be saved to: {person_dir}")

    # Determine the next image number to avoid overwriting
    existing_files = list(person_dir.glob("*.jpg"))
    count = 1
    if existing_files:
        # Extract numbers from filenames like '1.jpg', '55.jpg'
        existing_nums = []
        for f in existing_files:
            if f.stem.isdigit():
                existing_nums.append(int(f.stem))
        
        if existing_nums:
            count = max(existing_nums) + 1
    
    print(f"Starting capture at ID: {count}")
    print("------------------------------------------------")
    print("Press SPACE to capture an image")
    print("Press Q to quit")
    print("------------------------------------------------")

    while True:
        # Capture raw array (RGB)
        frame = picam2.capture_array()
        # Convert to BGR for OpenCV display/saving
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # Draw the count on the screen so you know how many you have
        cv2.putText(frame_bgr, f"Count: {count-1}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Capture - " + name, frame_bgr)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):  # SPACE => capture & save
            filename = person_dir / f"{count}.jpg"
            
            # Save the file
            cv2.imwrite(str(filename), frame_bgr)
            print(f"[SUCCESS] Saved: {filename}")
            
            # Increment count for next image
            count += 1
            
            # Small delay to prevent accidental double-clicks
            time.sleep(0.2) 

        elif key == ord('q') or key == 27:  # q or ESC => quit
            print("Finished capturing.")
            break

finally:
    cv2.destroyAllWindows()
    picam2.stop()