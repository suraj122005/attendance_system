import csv
import cv2
import numpy as np
import os
from datetime import datetime
import face_recognition  # Use this for both encoding and detection (consistent model)

def load_rgb_image_safe(path):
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

def capture_face_from_camera(name):
    """Captures a single face image from the camera and saves it temporarily"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(" Camera not accessible for capture!")
        return None
    
    print(f" Positioning {name}'s face in front of the camera. Press 'C' to capture, 'Q' to cancel.")
    temp_path = f"temp_{name.replace(' ', '_')}.jpg"  # Temporary file
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print(" Failed to read from camera. Retrying...")
            continue
        cv2.imshow("Capture Mode", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):  # Capture
            cv2.imwrite(temp_path, frame)
            print(f" Captured and saved {temp_path}")
            cap.release()
            cv2.destroyAllWindows()
            # Quick check: Ensure a face is in the captured image
            test_encodings = face_recognition.face_encodings(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not test_encodings:
                print(" No face detected in capture. Try again.")
                os.remove(temp_path)  # Clean up
                return None
            return temp_path
        elif key == ord('q'):  # Cancel
            cap.release()
            cv2.destroyAllWindows()
            return None
    
    cap.release()
    cv2.destroyAllWindows()
    return None

# ---------- Load known faces (initial hardcoded ones) ----------
known_faces_dir = "D:\\Advance_Attendance_Systems\\photos\\"

known_files = {
    "jobs": "jobs.jpg",
    "ratan tata": "tata.jpg",
    "sadmona": "sadmona.jpg",
    "tesla": "tesla.jpg",  # Fixed: Added comma
    "suraj": "suraj.jpg"
}

known_face_encodings = []
known_face_names = []

for name, filename in known_files.items():
    path = os.path.join(known_faces_dir, filename)
    encoding = get_face_encoding(path, name)
    if encoding is not None:
        known_face_encodings.append(encoding)
        known_face_names.append(name)

# ---------- Dynamic Addition of New Faces ----------
print("🔄 Initial faces loaded. Do you want to add new faces? (y/n)")
add_more = input().strip().lower()
while add_more == 'y':
    print("Enter the name of the new person:")
    new_name = input().strip()
    if not new_name:
        print(" Name cannot be empty.")
        continue
    
    print("Choose option: 1) Capture from camera, 2) Load from file")
    choice = input().strip()
    
    if choice == '1':
        # Capture from camera
        image_path = capture_face_from_camera(new_name)
        if image_path is None:
            print(" Capture failed or no face detected. Try again.")
            continue
    elif choice == '2':
        # Load from file
        print("Enter the full path to the image file (e.g., C:\\Users\\suraj\\OneDrive\\Pictures\\suraj.jpg):")
        image_path = input().strip()
        if not os.path.exists(image_path):
            print(" File not found.")
            continue
        if not os.path.isfile(image_path):  # New: Ensure it's a file, not a directory
            print(" Path is not a valid file. Please enter a file path with extension (e.g., .jpg).")
            continue
    else:
        print(" Invalid choice.")
        continue
    
    if image_path:
        encoding = get_face_encoding(image_path, new_name)
        if encoding is not None:
            known_face_encodings.append(encoding)
            known_face_names.append(new_name)
            print(f" Added {new_name} to known faces.")
        else:
            print(f" Failed to encode {new_name}. Check the image quality or try again.")
        # Clean up temp file if captured
        if image_path.startswith("temp_"):
            os.remove(image_path)
    
    print("Add another face? (y/n)")
    add_more = input().strip().lower()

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

        try:
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        except Exception as e:
            print(f" Face detection error: {e}")
            continue
        bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
            name = "Unknown"

            if True in matches:
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                name = known_face_names[best_match_index]

                if name in students:
                    students.remove(name)
                    current_time = datetime.now().strftime("%H-%M-%S")
                    writer.writerow([name, current_time])
                    print(f" Marked present: {name} at {current_time}")
            else:
                print(f" Unknown face detected (no match).")

            # Draw on the original BGR frame for display
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(bgr_frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(bgr_frame, (left, bottom - 25), (right, bottom), color, cv2.FILLED)
            cv2.putText(bgr_frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

        # Display the frame
        cv2.imshow("Attendance System", bgr_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

video_capture.release()
cv2.destroyAllWindows()
print(f" Attendance saved to {attendance_file}")

