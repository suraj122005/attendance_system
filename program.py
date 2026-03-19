import csv
import cv2
import numpy as np
import os
from datetime import datetime
import face_recognition  # Use this for both encoding and detection (consistent model)

def load_rgb_image_safe(path):
    """Safely loads an image as RGB uint8"""
    img = cv2.imread(path)
    if img is None:
        print(f" Failed to read: {path}")
        return None
    # Ensure it's RGB and uint8
    if len(img.shape) == 2:  # Grayscale
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 1:  # Single channel
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:  # Assume BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(img, dtype=np.uint8)

def get_face_encoding(image_path, name):
    """Encodes a single face image using face_recognition (dlib model)"""
    image = load_rgb_image_safe(image_path)
    if image is None:
        print(f" Skipping {name} (failed to load image).")
        return None

    try:
        # Use face_recognition for encoding (consistent with detection)
        encodings = face_recognition.face_encodings(image)
        if not encodings:
            print(f" No face detected in {name}.")
            return None
        print(f" Successfully encoded {name}")
        return encodings[0]  # Return the first encoding
    except Exception as e:
        print(f" Failed to encode {name}: {e}")
        return None

# ---------- Load known faces ----------
known_faces_dir = r"D:\attebdance_system\photos"

known_files = {
    "jobs": "jobs.jpg",
    "ratan tata": "tata.jpg",
    "sadmona": "sadmona.jpg",
    "tesla": "tesla.jpg"
}

known_face_encodings = []
known_face_names = []

for name, filename in known_files.items():
    path = os.path.join(known_faces_dir, filename)
    encoding = get_face_encoding(path, name)
    if encoding is not None:
        known_face_encodings.append(encoding)
        known_face_names.append(name)

if not known_face_encodings:
    print(" No valid face encodings found. Exiting.")
    exit()

students = known_face_names.copy()

# ---------- Start Camera ----------
video_capture = cv2.VideoCapture(0)
if not video_capture.isOpened():
    print(" Camera not accessible!")
    exit()

now = datetime.now()
current_date = now.strftime("%Y-%m-%d")
attendance_file = current_date + ".csv"

with open(attendance_file, 'w+', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Name", "Time"])  # Header row
    print(" Attendance tracking started... Press 'Q' to stop.")

    frame_count = 0  # For skipping frames to improve performance

    while True:
        ret, frame = video_capture.read()
        if not ret or frame is None or frame.size == 0:
            print(" Unable to read from camera or empty frame.")
            continue

        frame_count += 1
        if frame_count % 5 != 0:  # Process every 5th frame for performance
            continue

        # --- Ensure correct color format and data type ---
        # Check and convert to RGB if needed
        if len(frame.shape) == 2 or frame.shape[2] == 1:  # Grayscale or single channel
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:  # Assume BGR
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Ensure uint8 and contiguous
        if frame.dtype != np.uint8:
            frame = cv2.convertScaleAbs(frame)
        rgb_frame = np.ascontiguousarray(frame, dtype=np.uint8)

        # --- Debug info (uncomment for troubleshooting) ---
        # print(f"Frame dtype={rgb_frame.dtype}, shape={rgb_frame.shape}, contiguous={rgb_frame.flags['C_CONTIGUOUS']}")

        try:
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        except Exception as e:
            print(f" Face detection error: {e}")
            continue

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)  # Adjust tolerance if needed
            name = "Unknown"

            if True in matches:
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                name = known_face_names[best_match_index]

                if name in students:
                    students.remove(name)
                    current_time = datetime.now().strftime("%H:%M:%S")
                    writer.writerow([name, current_time])
                    print(f" Marked present: {name} at {current_time}")
            else:
                
                print(f" Unknown face detected (no match).")

            
            bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)  # Convert back for OpenCV display
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(bgr_frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(bgr_frame, (left, bottom - 25), (right, bottom), color, cv2.FILLED)
            cv2.putText(bgr_frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

        # Display the frame
        bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)  # Ensure BGR for imshow
        cv2.imshow("Attendance System", bgr_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

video_capture.release()
cv2.destroyAllWindows()
print(f" Attendance saved to {attendance_file}")
