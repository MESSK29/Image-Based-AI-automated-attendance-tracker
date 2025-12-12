import os
import json
import uuid
import cv2
import openpyxl
from openpyxl import Workbook
from datetime import datetime, timedelta
import calendar
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from deepface import DeepFace
import mediapipe as mp
from config import Config
from flask_mail import Mail, Message

# -----------------------
# App & Config
# -----------------------
app = Flask(__name__)
app.config.from_object(Config)

# Initialize Flask-Mail
mail = Mail(app)

# Ensure necessary folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['ATTENDANCE_FOLDER'], exist_ok=True)

USERS_FILE = 'users.json'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# -----------------------
# Helpers: dataset selection, users, files, image, deepface
# -----------------------
def get_dataset_folder():
    """
    Determine dataset folder based on session's selected year and branch.
    Expected structure: static/<year>/<branch> e.g. static/1st_year/csm_a
    If session doesn't have year/branch or folder not found, fall back to app.config['DATASET_PATH'].
    """
    try:
        year = session.get('year')
        branch = session.get('branch')
        if year and branch:
            candidate = os.path.join(app.root_path, 'static', year, branch)
            if os.path.isdir(candidate):
                return candidate
    except Exception as e:
        app.logger.debug(f"get_dataset_folder session check error: {e}")

    # Fallback to configured DATASET_PATH (convert to absolute path)
    fallback = app.config.get('DATASET_PATH')
    if not os.path.isabs(fallback):
        fallback = os.path.join(app.root_path, fallback)
    return fallback

def get_attendance_file():
    """Return the full path of the Excel sheet based on session year/branch."""
    year = session.get('year')
    branch = session.get('branch')
    if year and branch:
        return Config.get_excel_path(year, branch)
    # Fallback to a default file if session data is missing
    return os.path.join(app.config['ATTENDANCE_FOLDER'], 'default_attendance.xlsx')

def load_users():
    """Loads user data from the JSON file; create defaults if missing."""
    if not os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'w') as f:
            initial_users = {
                'teacher@gmail.com': {'password_hash': generate_password_hash('12345678'), 'role': 'teacher'},
                'admin@gmail.com': {'password_hash': generate_password_hash('1234567890'), 'role': 'admin'}
            }
            json.dump(initial_users, f, indent=4)
    with open(USERS_FILE, 'r') as f:
        return json.load(f)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def save_uploaded_file(file_storage):
    """Save uploaded FileStorage to upload folder and return full path."""
    filename = secure_filename(file_storage.filename)
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
    file_storage.save(save_path)
    return save_path

def get_face_crops_from_image(image_path):
    """Detect faces with MediaPipe and write temporary crop files."""
    crops = []
    img = cv2.imread(image_path)
    if img is None:
        return crops

    mp_face_detection = mp.solutions.face_detection
    with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.3) as detector:
        results = detector.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if results.detections:
            h, w = img.shape[:2]
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                x1 = max(int(bbox.xmin * w), 0)
                y1 = max(int(bbox.ymin * h), 0)
                x2 = min(int((bbox.xmin + bbox.width) * w), w)
                y2 = min(int((bbox.ymin + bbox.height) * h), h)
                if x2 - x1 > 10 and y2 - y1 > 10:
                    crop = img[y1:y2, x1:x2]
                    tmp_name = f"crop_{uuid.uuid4().hex}.jpg"
                    tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], tmp_name)
                    cv2.imwrite(tmp_path, crop)
                    crops.append(tmp_path)
    return crops

def deepface_find_matches_on_crop(crop_path, dataset_folder, model_name=None, detector_backend=None):
    """Run DeepFace.find on a single crop. Returns best-matched roll (filename sans ext) or None."""
    model_name = model_name or app.config.get('DEEPFACE_MODEL', 'Facenet')
    detector_backend = detector_backend or app.config.get('DEEPFACE_DETECTOR_BACKEND', 'opencv')

    try:
        df = DeepFace.find(
            img_path=crop_path,
            db_path=dataset_folder,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=False,
            silent=True
        )
    except Exception as e:
        app.logger.warning(f"DeepFace.find failed with backend {detector_backend}: {e}")
        return None

    if df is None:
        return None

    df0 = df[0] if isinstance(df, list) and len(df) > 0 else df
    try:
        if df0 is not None and not df0.empty:
            identity_path = df0.iloc[0].get('identity') if 'identity' in df0.columns else df0.iloc[0].values[0]
            if identity_path:
                roll = os.path.splitext(os.path.basename(identity_path))[0]
                return str(roll)
    except Exception as e:
        app.logger.error(f"Error parsing DeepFace.find result: {e}")

    return None

def recognize_faces_and_get_roll_numbers(image_path, dataset_folder):
    """Detect and recognize faces in a single/group image."""
    detected = set()

    # --- Step 1: Try DeepFace multi-face ---
    try:
        dfs = DeepFace.find(
            img_path=image_path,
            db_path=dataset_folder,
            model_name=app.config.get('DEEPFACE_MODEL', 'Facenet'),
            detector_backend=app.config.get('DEEPFACE_DETECTOR_BACKEND', 'opencv'),
            enforce_detection=False,
            silent=True
        )
        if dfs is not None:
            dfs = dfs if isinstance(dfs, list) else [dfs]
            for df in dfs:
                if df is not None and not df.empty:
                    identity_path = df.iloc[0].get('identity') if 'identity' in df.columns else df.iloc[0].values[0]
                    if identity_path:
                        roll = os.path.splitext(os.path.basename(identity_path))[0]
                        detected.add(str(roll))
            if detected:
                app.logger.debug(f"DeepFace multi-face detected: {detected}")
                return list(detected)
    except Exception as e:
        app.logger.warning(f"DeepFace direct multi-face failed: {e}")

    # --- Step 2: Fallback to MediaPipe crops ---
    crops = get_face_crops_from_image(image_path)
    app.logger.debug(f"Fallback: Found {len(crops)} face crops from {image_path}")

    for crop in crops:
        try:
            match = deepface_find_matches_on_crop(
                crop,
                dataset_folder,
                model_name=app.config.get('DEEPFACE_MODEL', 'Facenet'),
                detector_backend=app.config.get('DEEPFACE_DETECTOR_BACKEND', 'opencv')
            )
            app.logger.debug(f"Crop {crop} match -> {match}")
            if match:
                detected.add(match)
        finally:
            try:
                if os.path.exists(crop):
                    os.remove(crop)
            except Exception:
                pass

    return list(detected)

# -----------------------
# Excel attendance functions
# -----------------------
def load_student_data():
    students = {}
    attendance_file = get_attendance_file()
    try:
        wb = openpyxl.load_workbook(attendance_file)
        if 'Students' in wb.sheetnames:
            ws = wb['Students']
            for row in range(2, ws.max_row + 1):
                roll_number = ws.cell(row=row, column=1).value
                name = ws.cell(row=row, column=2).value
                if roll_number is not None:
                    students[str(roll_number)] = name
        wb.close()
    except Exception as e:
        app.logger.error(f"Error loading student data: {e}")
    return students

def validate_roll_number(roll_number, year, branch):
    """
    Validate if roll number exists in the Students sheet for given year/branch.
    Returns student name if found, None otherwise.
    """
    try:
        excel_path = Config.get_excel_path(year, branch)
        if not os.path.exists(excel_path):
            return None
        
        wb = openpyxl.load_workbook(excel_path)
        if 'Students' not in wb.sheetnames:
            wb.close()
            return None
        
        ws = wb['Students']
        for row in range(2, ws.max_row + 1):
            roll = ws.cell(row=row, column=1).value
            name = ws.cell(row=row, column=2).value
            if roll and str(roll).strip() == str(roll_number).strip():
                wb.close()
                return name if name else "Student"
        wb.close()
    except Exception as e:
        app.logger.error(f"Error validating roll number: {e}")
    return None

def get_student_attendance_data(roll_number, year, branch):
    """
    Get attendance data for a specific student.
    Returns dict with attendance records and statistics.
    """
    try:
        excel_path = Config.get_excel_path(year, branch)
        if not os.path.exists(excel_path):
            return None
        
        wb = openpyxl.load_workbook(excel_path)
        
        # Get student name
        student_name = "Student"
        if 'Students' in wb.sheetnames:
            ws = wb['Students']
            for row in range(2, ws.max_row + 1):
                roll = ws.cell(row=row, column=1).value
                if roll and str(roll).strip() == str(roll_number).strip():
                    student_name = ws.cell(row=row, column=2).value or "Student"
                    break
        
        # Collect attendance from all date sheets
        attendance_records = []
        present_count = 0
        absent_count = 0
        
        for sheet_name in wb.sheetnames:
            # Skip non-date sheets
            if sheet_name == 'Students':
                continue
            
            try:
                # Try to parse sheet name as date
                datetime.strptime(sheet_name, '%d.%m.%Y')
                ws = wb[sheet_name]
                
                # Find student's attendance in this sheet
                for row in range(2, ws.max_row + 1):
                    roll = ws.cell(row=row, column=1).value
                    if roll and str(roll).strip() == str(roll_number).strip():
                        status = ws.cell(row=row, column=3).value
                        attendance_records.append({
                            'date': sheet_name,
                            'status': status if status else 'A'
                        })
                        if status == 'P':
                            present_count += 1
                        else:
                            absent_count += 1
                        break
            except (ValueError, KeyError):
                # Not a date sheet, skip it
                continue
        
        wb.close()
        
        # Sort records by date
        attendance_records.sort(key=lambda x: datetime.strptime(x['date'], '%d.%m.%Y'))
        
        # Calculate statistics
        total_days = present_count + absent_count
        percentage = round((present_count / total_days * 100), 2) if total_days > 0 else 0
        
        # Get today's status
        today = datetime.now().strftime('%d.%m.%Y')
        today_status = None
        for record in attendance_records:
            if record['date'] == today:
                today_status = record['status']
                break
        
        return {
            'roll_number': roll_number,
            'name': student_name,
            'total_days': total_days,
            'present_count': present_count,
            'absent_count': absent_count,
            'percentage': percentage,
            'today_status': today_status,
            'attendance_records': attendance_records
        }
    except Exception as e:
        app.logger.error(f"Error getting student attendance data: {e}")
        return None

def update_attendance_sheet(detected_students_roll_numbers):
    today = datetime.now().strftime('%d.%m.%Y')
    attendance_file = get_attendance_file()
    
    # Ensure the directory exists before trying to save
    os.makedirs(os.path.dirname(attendance_file), exist_ok=True)

    try:
        wb = openpyxl.load_workbook(attendance_file)
    except FileNotFoundError:
        # If the file doesn't exist, create it with a Students sheet
        wb = Workbook()
        ws = wb.active
        ws.title = "Students"
        ws['A1'] = "Roll Number"
        ws['B1'] = "Name"
    except Exception as e:
        app.logger.error(f"Error loading workbook: {e}")
        return

    if 'Sheet' in wb.sheetnames:
        wb.remove(wb['Sheet'])

    if 'Students' not in wb.sheetnames:
        ws = wb.create_sheet(title='Students')
        ws['A1'] = "Roll Number"
        ws['B1'] = "Name"

    if today not in wb.sheetnames:
        ws_today = wb.create_sheet(title=today)
        students_ws = wb['Students']
        ws_today.cell(row=1, column=1, value="Roll Number")
        ws_today.cell(row=1, column=2, value="Name")
        ws_today.cell(row=1, column=3, value="Status")
        for row in range(2, students_ws.max_row + 1):
            ws_today.cell(row=row, column=1, value=students_ws.cell(row=row, column=1).value)
            ws_today.cell(row=row, column=2, value=students_ws.cell(row=row, column=2).value)
            ws_today.cell(row=row, column=3, value="A")
    else:
        ws_today = wb[today]

    for roll_number in detected_students_roll_numbers:
        updated = False
        for row in range(2, ws_today.max_row + 1):
            if str(ws_today.cell(row=row, column=1).value) == str(roll_number):
                ws_today.cell(row=row, column=3, value="P")
                updated = True
                break
        if not updated:
            next_row = ws_today.max_row + 1
            ws_today.cell(row=next_row, column=1, value=str(roll_number))
            ws_today.cell(row=next_row, column=2, value="")
            ws_today.cell(row=next_row, column=3, value="P")

    wb.save(attendance_file)
    wb.close()

# -----------------------
# Routes
# -----------------------
@app.route('/')
def index():
    # --- UPDATED REQUIREMENT: FORCE LOGIN ---
    # We clear the session here so that every time you access the root URL,
    # you are forced to log in again.
    session.clear()
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        role = request.form.get('role', 'teacher')
        year = request.form.get('year')
        branch = request.form.get('branch')

        # Handle student login
        if role == 'student':
            roll_number = request.form.get('roll_number', '').strip()
            
            if not roll_number or not year or not branch:
                flash('Please provide roll number, year, and branch.', 'danger')
                return render_template('login.html')
            
            # Validate student exists
            student_name = validate_roll_number(roll_number, year, branch)
            if student_name:
                session['logged_in'] = True
                session['role'] = 'student'
                session['roll_number'] = roll_number
                session['student_name'] = student_name
                session['year'] = year
                session['branch'] = branch
                flash(f'Welcome, {student_name}!', 'success')
                return redirect(url_for('student_dashboard'))
            else:
                flash('Invalid roll number or not found in the selected class.', 'danger')
                return render_template('login.html')
        
        # Handle teacher/admin login
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')

        users = load_users()
        user = users.get(email)
        if user and user.get('role') == role and check_password_hash(user.get('password_hash', ''), password):
            session['logged_in'] = True
            session['role'] = user['role']
            session['email'] = email
            
            # Store selected year/branch in session
            if year:
                session['year'] = year
            if branch:
                session['branch'] = branch

            flash('Login successful!', 'success')
            return redirect(url_for('main'))
        else:
            flash('Invalid email, password, or role.', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out successfully', 'info')
    return redirect(url_for('login'))

@app.route('/main')
def main():
    if 'logged_in' not in session:
        flash('Please log in to access this page.', 'warning')
        return redirect(url_for('login'))
    
    # Redirect students to their dashboard
    if session.get('role') == 'student':
        return redirect(url_for('student_dashboard'))
    
    attendance_file = get_attendance_file()
    today = datetime.now().strftime('%d.%m.%Y')
    total_students = 0
    present_students = 0
    try:
        wb = openpyxl.load_workbook(attendance_file)
        if 'Students' in wb.sheetnames:
            total_students = max(wb['Students'].max_row - 1, 0)
        if today in wb.sheetnames:
            ws = wb[today]
            for row in range(2, ws.max_row + 1):
                if ws.cell(row=row, column=3).value == 'P':
                    present_students += 1
        wb.close()
    except Exception:
        pass

    absent_students = max(total_students - present_students, 0)
    current_year = datetime.now().year

    return render_template('main.html',
                           role=session.get('role'),
                           email=session.get('email'),
                           total=total_students,
                           present=present_students,
                           absent=absent_students,
                           current_year=current_year,
                           year=session.get('year'),
                           branch=session.get('branch'))

@app.route('/dashboard_stats')
def get_dashboard_stats():
    if 'logged_in' not in session:
        return jsonify({'error': 'Not logged in'}), 401

    attendance_file = get_attendance_file()
    today = datetime.now().strftime('%d.%m.%Y')
    total_students = 0
    present_students = 0

    try:
        wb = openpyxl.load_workbook(attendance_file)
        if 'Students' in wb.sheetnames:
            total_students = max(wb['Students'].max_row - 1, 0)
        if today in wb.sheetnames:
            ws = wb[today]
            for row in range(2, ws.max_row + 1):
                if ws.cell(row=row, column=3).value == 'P':
                    present_students += 1
        wb.close()
    except Exception:
        pass

    absent_students = max(total_students - present_students, 0)
    return jsonify({
        'present': present_students,
        'absent': absent_students,
        'total': total_students
    })

@app.route('/upload_attendance', methods=['POST'])
def upload_attendance():
    if 'logged_in' not in session:
        flash('Please log in to upload files.', 'warning')
        return redirect(url_for('login'))

    if 'files[]' not in request.files:
        flash('No file part', 'danger')
        return redirect(url_for('main'))

    files = request.files.getlist('files[]')
    if not files or all(file.filename == '' for file in files):
        flash('No selected file', 'danger')
        return redirect(url_for('main'))

    dataset_folder = get_dataset_folder()
    all_detected_students = set()
    for file in files:
        if file and allowed_file(file.filename):
            save_path = save_uploaded_file(file)
            app.logger.info(f"Saved uploaded file to {save_path}")
            try:
                detected_roll_numbers = recognize_faces_and_get_roll_numbers(save_path, dataset_folder)
                app.logger.info(f"Detected from {save_path}: {detected_roll_numbers}")
                all_detected_students.update(detected_roll_numbers)
            except Exception as e:
                app.logger.error(f"Error recognizing faces in {save_path}: {e}")
            finally:
                try:
                    if os.path.exists(save_path):
                        os.remove(save_path)
                except Exception:
                    pass

    if all_detected_students:
        update_attendance_sheet(list(all_detected_students))
        flash('Attendance updated successfully!', 'success')
    else:
        flash('No faces detected or no matches found.', 'warning')

    return redirect(url_for('main'))

@app.route('/api/upload_image', methods=['POST'])
def api_upload_image():
    if 'logged_in' not in session:
        return jsonify({'error': 'Not logged in'}), 401

    file = request.files.get('file') or request.files.get('image')
    if not file or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file'}), 400

    save_path = save_uploaded_file(file)
    app.logger.info(f"API upload saved to {save_path}")

    try:
        detected_roll_numbers = recognize_faces_and_get_roll_numbers(save_path, get_dataset_folder())
        app.logger.info(f"API detection results: {detected_roll_numbers}")
    except Exception as e:
        app.logger.error(f"API recognition error: {e}")
        detected_roll_numbers = []

    try:
        if os.path.exists(save_path):
            os.remove(save_path)
    except Exception:
        pass

    if detected_roll_numbers:
        update_attendance_sheet(detected_roll_numbers)

    attendance_file = get_attendance_file()
    today = datetime.now().strftime('%d.%m.%Y')
    total_students = 0
    present_students = 0
    try:
        wb = openpyxl.load_workbook(attendance_file)
        if 'Students' in wb.sheetnames:
            total_students = max(wb['Students'].max_row - 1, 0)
        if today in wb.sheetnames:
            ws = wb[today]
            for row in range(2, ws.max_row + 1):
                if ws.cell(row=row, column=3).value == 'P':
                    present_students += 1
        wb.close()
    except Exception:
        pass

    absent_students = max(total_students - present_students, 0)
    return jsonify({
        'present': present_students,
        'absent': absent_students,
        'total': total_students,
        'recognized_rolls': detected_roll_numbers,
        'success': True
    })

@app.route('/download_report')
def download_report():
    if 'logged_in' not in session:
        flash('Please log in to download files.', 'warning')
        return redirect(url_for('login'))

    attendance_file = get_attendance_file()
    if os.path.exists(attendance_file):
        try:
            return send_file(attendance_file, as_attachment=True)
        except Exception as e:
            flash(f"An error occurred during download: {e}", 'danger')
            return redirect(url_for('main'))
    else:
        flash('Attendance file not found.', 'danger')
        return redirect(url_for('main'))

def mark_attendance(roll_number, status, date_str):
    attendance_file = get_attendance_file()
    os.makedirs(os.path.dirname(attendance_file), exist_ok=True)
    try:
        wb = openpyxl.load_workbook(attendance_file)
    except FileNotFoundError:
        wb = Workbook()

    date_obj = datetime.strptime(date_str, '%d.%m.%Y')
    date_sheet_name = date_obj.strftime('%d.%m.%Y')

    if date_sheet_name not in wb.sheetnames:
        ws_date = wb.create_sheet(title=date_sheet_name)
        ws_date['A1'] = "Roll Number"
        ws_date['B1'] = "Name"
        ws_date['C1'] = "Status"
        if 'Students' in wb.sheetnames:
            students_ws = wb['Students']
            for row in range(2, students_ws.max_row + 1):
                ws_date.cell(row=row, column=1, value=students_ws.cell(row=row, column=1).value)
                ws_date.cell(row=row, column=2, value=students_ws.cell(row=row, column=2).value)
                ws_date.cell(row=row, column=3, value="A")
    else:
        ws_date = wb[date_sheet_name]

    updated = False
    for row in range(2, ws_date.max_row + 1):
        if str(ws_date.cell(row=row, column=1).value) == str(roll_number):
            ws_date.cell(row=row, column=3, value=status)
            updated = True
            break

    if not updated:
        next_row = ws_date.max_row + 1
        ws_date.cell(row=next_row, column=1, value=str(roll_number))
        ws_date.cell(row=next_row, column=2, value="")
        ws_date.cell(row=next_row, column=3, value=status)

    wb.save(attendance_file)
    wb.close()

def get_unique_roll_numbers():
    attendance_file = get_attendance_file()
    rolls = set()
    try:
        wb = openpyxl.load_workbook(attendance_file)
        if 'Students' in wb.sheetnames:
            ws = wb['Students']
            for row in ws.iter_rows(min_row=2, values_only=True):
                if row[0] is not None:
                    rolls.add(str(row[0]))
        wb.close()
    except Exception as e:
        app.logger.error(f"Error getting unique roll numbers: {e}")
    return sorted(list(rolls))


# --- Student Routes ---
@app.route('/student_dashboard')
def student_dashboard():
    """Student dashboard showing personal attendance data"""
    if 'logged_in' not in session or session.get('role') != 'student':
        flash('Please log in as a student to access this page.', 'warning')
        return redirect(url_for('login'))
    
    roll_number = session.get('roll_number')
    year = session.get('year')
    branch = session.get('branch')
    
    if not roll_number or not year or not branch:
        flash('Session data missing. Please log in again.', 'warning')
        return redirect(url_for('login'))
    
    # Get student attendance data
    student_data = get_student_attendance_data(roll_number, year, branch)
    
    if not student_data:
        flash('Unable to retrieve attendance data.', 'danger')
        return redirect(url_for('login'))
    
    current_year = datetime.now().year
    
    return render_template('student_dashboard.html',
                          student_data=student_data,
                          current_year=current_year,
                          year=year,
                          branch=branch)



# --- Admin Routes ---
@app.route('/admin')
def admin_dashboard():
    if session.get('role') != 'admin':
        flash('Unauthorized access. Admin privileges required.', 'danger')
        return redirect(url_for('main'))
    return render_template('admin_dashboard.html')

@app.route('/set_dataset', methods=['POST'])
def set_dataset():
    if 'logged_in' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))

    year = request.form.get('year')
    branch = request.form.get('branch')

    if year:
        session['year'] = year
    if branch:
        session['branch'] = branch

    flash(f"Dataset set to {year} / {branch}", 'success')
    return redirect(url_for('main'))

@app.route('/admin/get_roll_numbers')
def admin_get_roll_numbers():
    if session.get('role') != 'admin':
        return jsonify({"error": "Unauthorized"}), 403
    rolls = get_unique_roll_numbers()
    return jsonify({"roll_numbers": rolls})

@app.route('/admin/edit_attendance', methods=['POST'])
def admin_edit_attendance():
    if session.get('role') != 'admin':
        return jsonify({"error": "Unauthorized"}), 403
    data = request.json
    date_str = data.get("date")
    roll = data.get("roll")
    status = data.get("status")

    if not all([date_str, roll, status]):
        return jsonify({"success": False, "message": "Missing data"}), 400

    try:
        mark_attendance(roll, status, date_str)
        return jsonify({"success": True})
    except Exception as e:
        app.logger.error(f"Error editing attendance: {e}")
        return jsonify({"success": False, "message": "An error occurred"}), 500


@app.route('/admin/refresh_attendance', methods=['POST'])
def admin_refresh_attendance():
    if session.get('role') != 'admin':
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    data = request.json
    passcode = data.get("passcode", "")
    ADMIN_PASSCODE = app.config.get('ADMIN_PASSCODE')

    if not ADMIN_PASSCODE:
        return jsonify({"success": False, "message": "Admin passcode is not configured."}), 500

    if passcode != ADMIN_PASSCODE:
        return jsonify({"success": False, "message": "Invalid passcode"}), 401

    try:
        attendance_file = get_attendance_file()
        if os.path.exists(attendance_file):
            wb = openpyxl.load_workbook(attendance_file)
            students_ws = None
            if 'Students' in wb.sheetnames:
                students_ws = wb['Students']

            new_wb = Workbook()
            if students_ws:
                new_ws = new_wb.active
                new_ws.title = 'Students'
                for row_data in students_ws.iter_rows(values_only=True):
                    new_ws.append(row_data)
            else:
                new_wb.active.title = 'Students'
                new_wb.active['A1'] = "Roll Number"
                new_wb.active['B1'] = "Name"

            new_wb.save(attendance_file)

        return jsonify({"success": True, "message": "Attendance data cleared"})
    except Exception as e:
        app.logger.error(f"Error clearing attendance: {e}")
        return jsonify({"success": False, "message": "An error occurred while clearing data."}), 500

@app.route("/admin/get_monthly_report", methods=["POST"])
def admin_get_monthly_report():
    if "role" not in session or session["role"] != "admin":
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    data = request.get_json()
    month = int(data.get("month"))
    year = int(data.get("year_value"))
    branch = session.get("branch")
    year_folder = session.get("year")

    excel_path = Config.get_excel_path(year_folder, branch)

    if not os.path.exists(excel_path):
        return jsonify({"success": False, "message": "Attendance file not found."})

    try:
        wb = openpyxl.load_workbook(excel_path)
    except Exception as e:
        return jsonify({"success": False, "message": f"Error loading file: {e}"})

    student_data = {}
    if 'Students' in wb.sheetnames:
        students_ws = wb['Students']
        for row in students_ws.iter_rows(min_row=2, values_only=True):
            if row[0] is not None:
                student_data[str(row[0])] = {'name': row[1], 'attendance': {}}

    start_date = datetime(year, month, 1)
    end_date = datetime(year, month, calendar.monthrange(year, month)[1])
    dates_in_month = [start_date + timedelta(days=i) for i in range((end_date - start_date).days + 1)]
    
    dates_header = [d.strftime('%d.%m.%Y') for d in dates_in_month]

    for sheet_name in wb.sheetnames:
        try:
            sheet_date = datetime.strptime(sheet_name, '%d.%m.%Y')
            if sheet_date.month == month and sheet_date.year == year:
                ws = wb[sheet_name]
                for row in ws.iter_rows(min_row=2, values_only=True):
                    roll = str(row[0])
                    status = row[2]
                    if roll in student_data:
                        student_data[roll]['attendance'][sheet_name] = status
        except (ValueError, KeyError):
            continue
    wb.close()

    consolidated_records = []
    for roll, data in student_data.items():
        present_count = 0
        absent_count = 0
        daily_status = []
        for date_str in dates_header:
            status = data['attendance'].get(date_str, 'A')
            daily_status.append(status)
            if status == 'P':
                present_count += 1
            elif status == 'A':
                absent_count += 1
        
        total_days = present_count + absent_count
        percentage = (present_count / total_days * 100) if total_days > 0 else 0
        
        consolidated_records.append({
            'roll': roll,
            'name': data['name'],
            'present_count': present_count,
            'absent_count': absent_count,
            'percentage': round(percentage, 2),
            'daily_status': daily_status
        })
    
    consolidated_records.sort(key=lambda x: x['roll'])

    return jsonify({
        "success": True,
        "dates": dates_header,
        "records": consolidated_records
    })

@app.route("/admin/download_monthly_report", methods=["GET"])
def admin_download_monthly_report():
    if "role" not in session or session["role"] != "admin":
        flash("Unauthorized", "danger")
        return redirect(url_for("main"))
        
    month = int(request.args.get("month"))
    year_value = int(request.args.get("year_value"))
    branch = session.get("branch")
    year_folder = session.get("year")

    excel_path = Config.get_excel_path(year_folder, branch)
    if not os.path.exists(excel_path):
        flash("No attendance file found", "danger")
        return redirect(url_for("main"))

    wb = openpyxl.load_workbook(excel_path)

    new_wb = Workbook()
    new_ws = new_wb.active
    new_ws.append(["Roll Number", "Name", "Status", "Date"])
    
    for sheet_name in wb.sheetnames:
        try:
            sheet_date = datetime.strptime(sheet_name, '%d.%m.%Y')
            if sheet_date.month == month and sheet_date.year == year_value:
                ws = wb[sheet_name]
                for row in ws.iter_rows(min_row=2, values_only=True):
                    new_ws.append(list(row) + [sheet_name])
        except (ValueError, KeyError):
            continue
    wb.close()

    tmp_path = os.path.join(app.config['ATTENDANCE_FOLDER'], f"Monthly_{branch}{month}{year_value}.xlsx")
    os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
    new_wb.save(tmp_path)
    new_wb.close()

    return send_file(tmp_path, as_attachment=True)

@app.route('/send_email_report', methods=['POST'])
def send_email_report():
    """Send attendance report via email"""
    if 'logged_in' not in session:
        return jsonify({'success': False, 'message': 'Not logged in'}), 401
    
    data = request.get_json()
    recipient_email = data.get('email', '').strip()
    month = data.get('month')
    year_value = data.get('year_value')
    
    # Validate email
    if not recipient_email or '@' not in recipient_email:
        return jsonify({'success': False, 'message': 'Invalid email address'}), 400
    
    # Check if email is configured
    if not app.config.get('MAIL_USERNAME') or not app.config.get('MAIL_PASSWORD'):
        return jsonify({
            'success': False, 
            'message': 'Email is not configured. Please set MAIL_USERNAME and MAIL_PASSWORD in config.py'
        }), 500
    
    try:
        branch = session.get('branch')
        year_folder = session.get('year')
        
        # Get the attendance file path
        excel_path = Config.get_excel_path(year_folder, branch)
        
        if not os.path.exists(excel_path):
            return jsonify({'success': False, 'message': 'Attendance file not found'}), 404
        
        # If month and year are provided, generate monthly report
        if month and year_value:
            wb = openpyxl.load_workbook(excel_path)
            new_wb = Workbook()
            new_ws = new_wb.active
            new_ws.title = "Monthly Report"
            new_ws.append(["Roll Number", "Name", "Status", "Date"])
            
            month_int = int(month)
            year_int = int(year_value)
            
            for sheet_name in wb.sheetnames:
                try:
                    sheet_date = datetime.strptime(sheet_name, '%d.%m.%Y')
                    if sheet_date.month == month_int and sheet_date.year == year_int:
                        ws = wb[sheet_name]
                        for row in ws.iter_rows(min_row=2, values_only=True):
                            new_ws.append(list(row) + [sheet_name])
                except (ValueError, KeyError):
                    continue
            wb.close()
            
            # Save to temp file
            tmp_path = os.path.join(app.config['ATTENDANCE_FOLDER'], f"Monthly_{branch}_{month}_{year_value}.xlsx")
            os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
            new_wb.save(tmp_path)
            new_wb.close()
            
            attachment_path = tmp_path
            month_names = ["January", "February", "March", "April", "May", "June",
                          "July", "August", "September", "October", "November", "December"]
            report_period = f"{month_names[month_int - 1]} {year_int}"
        else:
            # Send the full attendance file
            attachment_path = excel_path
            report_period = "All Records"
        
        # Create email message
        msg = Message(
            subject=f"Attendance Report - {report_period}",
            sender=app.config.get('MAIL_DEFAULT_SENDER') or app.config.get('MAIL_USERNAME'),
            recipients=[recipient_email]
        )
        
        # Email body
        msg.body = f"""
Dear User,

Please find attached the attendance report for {report_period}.

Report Details:
- Branch: {branch}
- Year: {year_folder}
- Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}

This is an automated email from the Face Recognition Attendance System.

Best regards,
Attendance Management System
        """
        
        msg.html = f"""
<html>
<body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
    <div style="max-width: 600px; margin: 0 auto; padding: 20px; border: 1px solid #ddd; border-radius: 10px;">
        <h2 style="color: #667eea; border-bottom: 2px solid #667eea; padding-bottom: 10px;">Attendance Report</h2>
        
        <p>Dear User,</p>
        
        <p>Please find attached the attendance report for <strong>{report_period}</strong>.</p>
        
        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 5px; margin: 20px 0;">
            <h3 style="margin-top: 0; color: #667eea;">Report Details</h3>
            <table style="width: 100%; border-collapse: collapse;">
                <tr>
                    <td style="padding: 8px; font-weight: bold;">Branch:</td>
                    <td style="padding: 8px;">{branch}</td>
                </tr>
                <tr>
                    <td style="padding: 8px; font-weight: bold;">Year:</td>
                    <td style="padding: 8px;">{year_folder}</td>
                </tr>
                <tr>
                    <td style="padding: 8px; font-weight: bold;">Period:</td>
                    <td style="padding: 8px;">{report_period}</td>
                </tr>
                <tr>
                    <td style="padding: 8px; font-weight: bold;">Generated on:</td>
                    <td style="padding: 8px;">{datetime.now().strftime('%d-%m-%Y %H:%M:%S')}</td>
                </tr>
            </table>
        </div>
        
        <p style="color: #666; font-size: 14px; margin-top: 30px;">This is an automated email from the Face Recognition Attendance System.</p>
        
        <div style="margin-top: 20px; padding-top: 20px; border-top: 1px solid #ddd; color: #999; font-size: 12px;">
            <p>Best regards,<br>Attendance Management System</p>
        </div>
    </div>
</body>
</html>
        """
        
        # Attach the Excel file
        with open(attachment_path, 'rb') as f:
            filename = os.path.basename(attachment_path)
            msg.attach(filename, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", f.read())
        
        # Send email
        mail.send(msg)
        
        # Clean up temp file if it was created for monthly report
        if month and year_value and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except:
                pass
        
        return jsonify({
            'success': True, 
            'message': f'Report sent successfully to {recipient_email}'
        })
        
    except Exception as e:
        app.logger.error(f"Error sending email: {e}")
        return jsonify({
            'success': False, 
            'message': f'Failed to send email: {str(e)}'
        }), 500


if __name__ == '__main__':
    load_users()
    app.run(debug=True, host='0.0.0.0', port=5000)