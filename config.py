import os

class Config:
    # -----------------------
    # Flask settings
    # -----------------------
    SECRET_KEY = "supersecretkey"  # Change this in production

    # -----------------------
    # Base directory
    # -----------------------
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # -----------------------
    # Folders & files
    # -----------------------
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")  # For uploaded images
    DATASET_PATH = os.path.join(BASE_DIR, "static", "dataset")  # Folder with student face images
    ATTENDANCE_FOLDER = os.path.join(BASE_DIR, "attendance")    # Root folder for Excel sheets

    # -----------------------
    # DeepFace settings
    # -----------------------
    DEEPFACE_MODEL = "Facenet"          # Use Facenet for face recognition
    DEEPFACE_DETECTOR_BACKEND = "opencv"  # Detector backend (can also use "retinaface")

    # -----------------------
    # Admin settings
    # -----------------------
    ADMIN_PASSCODE = "Kommasani"          # Required for clearing attendance in admin dashboard

    # -----------------------
    # Email settings
    # -----------------------
    # Email configuration for sending reports
    MAIL_SERVER = "smtp.gmail.com"        # SMTP server (Gmail by default)
    MAIL_PORT = 587                        # SMTP port (587 for TLS)
    MAIL_USE_TLS = True                    # Use TLS encryption
    MAIL_USERNAME = "ekshvaksai20202021@gmail.com"                     # Your email address (e.g., "your-email@gmail.com")
    MAIL_PASSWORD = "Saibaba12#####"                     # Your email password or app-specific password
    MAIL_DEFAULT_SENDER = "saileshmalladi@gmail.com"               # Default sender email (same as MAIL_USERNAME)

    # -----------------------
    # Helper methods
    # -----------------------
    @staticmethod
    def get_excel_path(year, branch):
        """Return the full path of the Excel sheet for the selected year and branch."""
        folder_path = os.path.join(Config.ATTENDANCE_FOLDER, year)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        return os.path.join(folder_path, f"{branch}.xlsx")

    @staticmethod
    def get_monthly_report_path(year, branch, month):
        """Return path for temporary monthly report download."""
        folder_path = os.path.join(Config.ATTENDANCE_FOLDER, "monthly_reports", year)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        return os.path.join(folder_path, f"{branch}_{month}.xlsx")