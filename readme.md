Face Recognition Attendance System

This is a Face Recognition Attendance System built with Python and Flask.
It uses DeepFace and MediaPipe to detect and recognize faces, and keeps attendance records in an Excel file.

Features

Teacher/Admin login system with roles.

Multi-face recognition using DeepFace.

Fallback to MediaPipe for detection if DeepFace fails.

Upload images to automatically mark attendance.

Attendance stored in Excel (attendance.xlsx) with date-wise sheets.

Download attendance report as Excel file.

REST API endpoint to upload an image for recognition and attendance marking.

Auto-creates necessary folders and Excel structure if missing.

Folder Structure

project/
├─ app.py
├─ config.py
├─ users.json
├─ requirements.txt
├─ README.md
├─ uploads/ (Temporary uploaded images)
├─ static/
│ └─ dataset/ (Student face images, filename = roll number)
└─ attendance.xlsx (Excel attendance records)

Installation

Clone the repository:

git clone <repo_url>
cd project


Create a virtual environment and activate it:

# Linux / Mac
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate


Install dependencies:

pip install -r requirements.txt


Make sure required folders exist:

mkdir uploads
mkdir -p static/dataset

Configuration

Edit config.py to adjust settings:

SECRET_KEY – Flask session key

UPLOAD_FOLDER – folder for temporary uploaded images

DATASET_PATH – folder containing student face images

ATTENDANCE_FILE – Excel file to save attendance

DEEPFACE_MODEL – recognition model (default: Facenet)

DEEPFACE_DETECTOR_BACKEND – detection backend (opencv/mtcnn/etc.)

Running the App
python app.py


Access the app at: http://0.0.0.0:5000

Default users (users.json):

Admin: admin@gmail.com / 1234567890

Teacher: teacher@gmail.com / 12345678

Usage

Login as Admin/Teacher.

Go to Main Dashboard:

View total, present, and absent students.

Upload images for attendance.

Download Excel report using Download Report button.

Excel structure:

Students sheet: all registered students.

dd.mm.yyyy sheets: attendance status per day (P = Present, A = Absent).

API Endpoint

POST /api/upload_image

Form Data Parameter: file or image (image file)

Response Example:

{
  "present": 10,
  "absent": 5,
  "total": 15,
  "recognized_rolls": ["23KN1A42F6", "23KN1A42D7"],
  "success": true
}

Notes

Store student images in static/dataset/ with filename = roll number (e.g., 23KN1A42F6.jpg).

App auto-creates attendance.xlsx if missing.

Supports multiple face recognition in group images.

Uses DeepFace for recognition and MediaPipe as a fallback.

Temporary uploaded images are deleted after processing.

Dependencies

All dependencies are listed in requirements.txt. Key packages include:

Flask

Werkzeug

opencv-python

mediapipe

deepface

openpyxl

numpy

pandas

License

This project is for educational purposes. Modify and extend as needed.