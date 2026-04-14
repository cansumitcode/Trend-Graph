"""
=============================================================
  AUTOMATIC ATTENDANCE SYSTEM USING FACE RECOGNITION
  Case Study 3 - Electronics Engineering
=============================================================
  Tasks Covered:
  a) Alternative solutions for attendance
  b) Capture face images of students
  c) Apply Fourier Transformation for frequency analysis
  d) Extract low frequency components from images
  e) Identify specific employee/student
=============================================================
"""

import cv2
import numpy as np
import os
import json
import csv
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime
from scipy.fft import fft2, ifft2, fftshift
from PIL import Image


# ─────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────
BASE_DIR        = "/home/claude/attendance_data"
DATASET_DIR     = os.path.join(BASE_DIR, "dataset")
FOURIER_DIR     = os.path.join(BASE_DIR, "fourier_output")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance_log.csv")
MODEL_FILE      = os.path.join(BASE_DIR, "face_model.yml")
REPORT_DIR      = os.path.join(BASE_DIR, "reports")

for d in [BASE_DIR, DATASET_DIR, FOURIER_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

IMG_SIZE       = (100, 100)   # Resize for consistent processing
LOW_FREQ_RATIO = 0.15         # Keep 15% of low frequency components
RECOGNITION_THRESHOLD = 70    # LBPH confidence threshold (lower = stricter)


# ─────────────────────────────────────────────────────────
#  STUDENT / EMPLOYEE DATABASE
# ─────────────────────────────────────────────────────────
STUDENT_DB = {
    0: {"name": "Aarav Sharma",   "roll": "EE001", "dept": "Electronics Engg"},
    1: {"name": "Priya Patil",    "roll": "EE002", "dept": "Electronics Engg"},
    2: {"name": "Rohit Kulkarni", "roll": "EE003", "dept": "Electronics Engg"},
    3: {"name": "Sneha Desai",    "roll": "EE004", "dept": "Electronics Engg"},
    4: {"name": "Vikram Joshi",   "roll": "EE005", "dept": "Electronics Engg"},
}


# ─────────────────────────────────────────────────────────
#  UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────
def banner(title):
    """Print a formatted banner."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def log(msg, tag="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    symbols = {"INFO": "►", "OK": "✔", "ERR": "✘", "WARN": "⚠", "STEP": "◆"}
    sym = symbols.get(tag, "►")
    print(f"  [{ts}] {sym}  {msg}")


# ─────────────────────────────────────────────────────────
#  TASK A — ALTERNATIVE SOLUTIONS
# ─────────────────────────────────────────────────────────
def task_a_alternative_solutions():
    banner("TASK A: Alternative Attendance System Solutions")

    solutions = [
        {
            "No": 1,
            "Method": "Card-Based (RFID/Smart Card)",
            "Technology": "RFID Reader + Smart Card",
            "Pros": "Simple, Low cost",
            "Cons": "Proxy possible, Card can be lost/stolen",
            "Security": "Low"
        },
        {
            "No": 2,
            "Method": "Fingerprint Biometric",
            "Technology": "Capacitive/Optical Sensor",
            "Pros": "Unique, No proxy",
            "Cons": "Hygiene issues, Contact needed",
            "Security": "High"
        },
        {
            "No": 3,
            "Method": "Face Recognition (CHOSEN)",
            "Technology": "Camera + CV/DL Algorithms",
            "Pros": "Contactless, Accurate, Secure",
            "Cons": "Lighting sensitive, Compute needed",
            "Security": "Very High"
        },
        {
            "No": 4,
            "Method": "Iris Recognition",
            "Technology": "IR Camera + Pattern Match",
            "Pros": "Extremely accurate",
            "Cons": "Expensive, Intrusive",
            "Security": "Very High"
        },
        {
            "No": 5,
            "Method": "OTP / Mobile App",
            "Technology": "Smartphone + GPS/QR Code",
            "Pros": "Convenient, Contactless",
            "Cons": "Buddy punching possible, Network dependent",
            "Security": "Medium"
        },
        {
            "No": 6,
            "Method": "Voice Recognition",
            "Technology": "Microphone + Voice ML Model",
            "Pros": "Hands-free, Contactless",
            "Cons": "Noise sensitive, Spoofing risk",
            "Security": "Medium"
        },
    ]

    print(f"\n  {'No':<4} {'Method':<28} {'Security':<12} {'Cons'}")
    print("  " + "-" * 70)
    for s in solutions:
        marker = " ◄ SELECTED" if "CHOSEN" in s["Method"] else ""
        print(f"  {s['No']:<4} {s['Method']:<28} {s['Security']:<12} {s['Cons']}{marker}")

    print("""
  WHY FACE RECOGNITION?
  ─────────────────────
  ✔  Completely contactless — hygienic (post-COVID necessity)
  ✔  No physical token needed — cannot forget or lose it
  ✔  Works passively — student just walks past the camera
  ✔  Real-time identification — sub-second response
  ✔  Immune to proxy attendance (cannot share your face)
  ✔  Fourier Transform enables low-noise feature extraction
""")
    return solutions


# ─────────────────────────────────────────────────────────
#  TASK B — GENERATE SYNTHETIC FACE IMAGES
# ─────────────────────────────────────────────────────────
def generate_synthetic_face(student_id, variation=0):
    """
    Generate a synthetic grayscale face-like image for demo purposes.
    In real system: use webcam capture or existing photo dataset.
    The image simulates facial structure (oval, eyes, nose, mouth).
    """
    img = np.ones((100, 100), dtype=np.uint8) * 200  # light background

    # Seed for consistent per-student appearance
    rng = np.random.RandomState(student_id * 100 + variation)

    # Face oval
    face_color = 180 + rng.randint(-20, 20)
    cv2.ellipse(img, (50, 55), (35, 42), 0, 0, 360, face_color, -1)

    # Add subtle texture (skin variation)
    noise = rng.randint(-15, 15, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Eyes (position varies slightly per student)
    ey = 45 + rng.randint(-3, 3)
    ex_l, ex_r = 35 + rng.randint(-3,3), 65 + rng.randint(-3,3)
    eye_size = 5 + student_id % 2
    cv2.ellipse(img, (ex_l, ey), (eye_size, 3), 0, 0, 360, 60, -1)
    cv2.ellipse(img, (ex_r, ey), (eye_size, 3), 0, 0, 360, 60, -1)
    # Iris
    cv2.circle(img, (ex_l, ey), 2, 30, -1)
    cv2.circle(img, (ex_r, ey), 2, 30, -1)

    # Eyebrows
    cv2.line(img, (ex_l-6, ey-6), (ex_l+6, ey-6), 80, 2)
    cv2.line(img, (ex_r-6, ey-6), (ex_r+6, ey-6), 80, 2)

    # Nose
    ny = 60 + rng.randint(-2, 2)
    pts = np.array([[50, ny-5], [45, ny+5], [55, ny+5]], np.int32)
    cv2.polylines(img, [pts], True, 120, 1)

    # Mouth
    my = 72 + rng.randint(-2, 2)
    mouth_w = 10 + student_id % 3
    cv2.ellipse(img, (50, my), (mouth_w, 4), 0, 0, 180, 100, 2)

    # Hair (top of head — distinguishing feature per student)
    hair_styles = [
        lambda i: cv2.ellipse(i, (50, 20), (35, 18), 0, 180, 360, 60, -1),
        lambda i: [cv2.line(i, (20+j*5, 13), (22+j*5, 28), 50, 2) for j in range(8)],
        lambda i: cv2.ellipse(i, (50, 18), (38, 22), 0, 180, 360, 40, -1),
        lambda i: cv2.rectangle(i, (18, 10), (82, 25), 70, -1),
        lambda i: cv2.ellipse(i, (50, 16), (30, 14), 0, 180, 360, 90, -1),
    ]
    try:
        result = hair_styles[student_id % len(hair_styles)](img)
    except Exception:
        pass

    # Add slight blur (simulates real photo)
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    return img


def task_b_capture_faces():
    banner("TASK B: Capture / Store Face Images of Students")

    total_saved = 0
    samples_per_student = 8  # multiple samples for better training

    log("Generating face images for all students in group...")
    print()

    for sid, info in STUDENT_DB.items():
        student_dir = os.path.join(DATASET_DIR, f"student_{sid}")
        os.makedirs(student_dir, exist_ok=True)

        for v in range(samples_per_student):
            face_img = generate_synthetic_face(sid, variation=v)
            filename = os.path.join(student_dir, f"face_{v:02d}.jpg")
            cv2.imwrite(filename, face_img)
            total_saved += 1

        log(f"  [{info['roll']}] {info['name']:20s} — {samples_per_student} images saved", "OK")

    print()
    log(f"Total images captured: {total_saved}", "OK")
    log(f"Dataset saved to: {DATASET_DIR}", "OK")

    # Save sample grid image
    _save_sample_grid()
    return total_saved


def _save_sample_grid():
    """Save a visualization grid of all students' sample faces."""
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    fig.patch.set_facecolor('#0d1117')
    fig.suptitle('Student Face Dataset — Sample Images', color='white',
                 fontsize=14, fontweight='bold', y=1.02)

    for sid, info in STUDENT_DB.items():
        img = generate_synthetic_face(sid, variation=0)
        # axes is shape (2,5); use row 0 for first 5, row 1 for next 5
        row, col = divmod(sid, 5)
        ax = axes[row][col]
        ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax.set_title(f"{info['name'].split()[0]}\n{info['roll']}",
                     color='#58a6ff', fontsize=9, fontweight='bold')
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor('#238636')
            spine.set_linewidth(2)

    # Hide unused subplots
    for i in range(len(STUDENT_DB), 10):
        r, c = divmod(i, 5)
        axes[r][c].axis('off')

    plt.tight_layout()
    path = os.path.join(REPORT_DIR, "student_faces_grid.png")
    plt.savefig(path, dpi=120, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    log(f"Face grid saved → {path}", "OK")


# ─────────────────────────────────────────────────────────
#  TASK C — FOURIER TRANSFORMATION
# ─────────────────────────────────────────────────────────
def task_c_fourier_transform(student_id=0):
    banner("TASK C: Fourier Transformation — Frequency Analysis")

    img = generate_synthetic_face(student_id, variation=0)
    info = STUDENT_DB[student_id]

    log(f"Applying 2D Fourier Transform on: {info['name']}")
    log(f"Image shape: {img.shape}, dtype: {img.dtype}")

    # ── 2D FFT ──────────────────────────────────────────
    fft_result  = fft2(img.astype(np.float64))
    fft_shifted = fftshift(fft_result)          # shift DC to center
    magnitude   = np.abs(fft_shifted)
    magnitude_log = np.log1p(magnitude)         # log scale for visibility
    phase       = np.angle(fft_shifted)

    # ── Frequency statistics ─────────────────────────────
    total_energy = np.sum(magnitude ** 2)
    h, w = magnitude.shape

    # Create radial frequency map
    cy, cx = h // 2, w // 2
    Y, X   = np.ogrid[:h, :w]
    radius = np.sqrt((X - cx)**2 + (Y - cy)**2)
    max_r  = np.sqrt(cx**2 + cy**2)

    low_mask  = radius <= (max_r * LOW_FREQ_RATIO)
    mid_mask  = (radius > max_r * LOW_FREQ_RATIO) & (radius <= max_r * 0.5)
    high_mask = radius > max_r * 0.5

    low_energy  = np.sum((magnitude * low_mask)  ** 2)
    mid_energy  = np.sum((magnitude * mid_mask)  ** 2)
    high_energy = np.sum((magnitude * high_mask) ** 2)

    print(f"""
  FFT FREQUENCY ANALYSIS RESULTS:
  ────────────────────────────────
  Image Size          : {w} x {h} pixels
  Total Frequency Components: {w * h}
  DC Component (0,0)  : {magnitude[cy][cx]:.2f}

  ENERGY DISTRIBUTION:
  ┌─────────────────┬──────────────┬──────────┐
  │ Frequency Band  │ Energy       │ %        │
  ├─────────────────┼──────────────┼──────────┤
  │ Low  (0–15%)    │ {low_energy:12.2f} │ {100*low_energy/total_energy:7.2f}% │
  │ Mid  (15–50%)   │ {mid_energy:12.2f} │ {100*mid_energy/total_energy:7.2f}% │
  │ High (50–100%)  │ {high_energy:12.2f} │ {100*high_energy/total_energy:7.2f}% │
  │ TOTAL           │ {total_energy:12.2f} │ 100.00%  │
  └─────────────────┴──────────────┴──────────┘

  KEY INSIGHT: Low frequency components carry ~{100*low_energy/total_energy:.0f}% of total image
  energy — these encode the core facial structure (shape, tone)
  while high frequencies encode edges and fine texture details.
""")

    # ── Save visualization ───────────────────────────────
    fig = plt.figure(figsize=(16, 5))
    fig.patch.set_facecolor('#0d1117')

    titles = ['Original Face Image', 'FFT Magnitude Spectrum\n(Log Scale)',
              'FFT Phase Spectrum', 'Frequency Energy\nDistribution']
    images = [img, magnitude_log, phase, None]
    cmaps  = ['gray', 'inferno', 'hsv', None]

    for i in range(3):
        ax = fig.add_subplot(1, 4, i+1)
        ax.imshow(images[i], cmap=cmaps[i])
        ax.set_title(titles[i], color='white', fontsize=10, fontweight='bold', pad=8)
        ax.axis('off')
        ax.set_facecolor('#0d1117')

    # Pie chart for energy distribution
    ax4 = fig.add_subplot(1, 4, 4)
    ax4.set_facecolor('#0d1117')
    energies = [low_energy/total_energy*100, mid_energy/total_energy*100, high_energy/total_energy*100]
    labels   = ['Low\nFreq', 'Mid\nFreq', 'High\nFreq']
    colors   = ['#238636', '#d29922', '#da3633']
    explode  = (0.1, 0, 0)
    wedges, texts, autotexts = ax4.pie(
        energies, labels=labels, colors=colors, explode=explode,
        autopct='%1.1f%%', startangle=90,
        textprops={'color': 'white', 'fontsize': 9},
        wedgeprops={'edgecolor': '#0d1117', 'linewidth': 2}
    )
    for at in autotexts:
        at.set_color('white')
        at.set_fontweight('bold')
    ax4.set_title('Energy Distribution\nby Frequency Band', color='white',
                  fontsize=10, fontweight='bold', pad=8)

    fig.suptitle(f'2D Fourier Transform Analysis — {info["name"]} ({info["roll"]})',
                 color='#58a6ff', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = os.path.join(FOURIER_DIR, f"fft_analysis_student_{student_id}.png")
    plt.savefig(path, dpi=130, bbox_inches='tight', facecolor='#0d1117')
    plt.close()

    log(f"FFT visualization saved → {path}", "OK")
    return fft_shifted, magnitude, phase


# ─────────────────────────────────────────────────────────
#  TASK D — LOW FREQUENCY EXTRACTION
# ─────────────────────────────────────────────────────────
def task_d_low_frequency_extraction(student_id=0):
    banner("TASK D: Extract Low Frequency Components")

    img = generate_synthetic_face(student_id, variation=0).astype(np.float64)
    info = STUDENT_DB[student_id]

    log(f"Extracting low-frequency components for: {info['name']}")

    fft_shifted = fftshift(fft2(img))
    h, w = img.shape
    cy, cx = h // 2, w // 2
    Y, X   = np.ogrid[:h, :w]
    radius = np.sqrt((X - cx)**2 + (Y - cy)**2)
    max_r  = np.sqrt(cx**2 + cy**2)

    results = {}
    ratios  = [0.05, 0.10, 0.15, 0.25, 0.50]   # 5%, 10%, 15%, 25%, 50% low-freq

    fig, axes = plt.subplots(2, len(ratios)+1, figsize=(16, 6))
    fig.patch.set_facecolor('#0d1117')

    # Original
    axes[0][0].imshow(img, cmap='gray')
    axes[0][0].set_title('Original\nFace', color='white', fontsize=9, fontweight='bold')
    axes[0][0].axis('off')
    axes[1][0].axis('off')
    axes[1][0].text(0.5, 0.5, 'Original\nImage', ha='center', va='center',
                    color='#58a6ff', fontsize=9, transform=axes[1][0].transAxes)

    for i, ratio in enumerate(ratios):
        # Create low-pass mask (circle in frequency domain)
        mask = (radius <= max_r * ratio).astype(np.float64)

        # Apply mask to FFT
        fft_filtered = fft_shifted * mask

        # Inverse FFT → get filtered image
        img_filtered = np.abs(np.fft.ifft2(np.fft.ifftshift(fft_filtered)))
        img_filtered = np.clip(img_filtered, 0, 255).astype(np.uint8)

        # MSE and PSNR vs original
        mse  = np.mean((img.astype(np.float64) - img_filtered.astype(np.float64))**2)
        psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')

        n_components_kept = int(np.sum(mask))
        compression = 100 * (1 - n_components_kept / (h * w))

        results[ratio] = {
            "ratio": ratio,
            "components_kept": n_components_kept,
            "compression_pct": compression,
            "mse": mse,
            "psnr_db": psnr,
            "filtered_image": img_filtered
        }

        col = i + 1
        axes[0][col].imshow(img_filtered, cmap='gray')
        axes[0][col].set_title(
            f'LF {int(ratio*100)}%\n({n_components_kept} freq)',
            color='#58a6ff', fontsize=8, fontweight='bold'
        )
        axes[0][col].axis('off')

        # Mask visualization
        axes[1][col].imshow(mask, cmap='Blues')
        axes[1][col].set_title(f'PSNR: {psnr:.1f}dB\nMSE: {mse:.1f}',
                               color='#d29922', fontsize=7)
        axes[1][col].axis('off')

        log(f"  LF {int(ratio*100):3d}%: {n_components_kept:5d} components, "
            f"Compression {compression:.1f}%, PSNR {psnr:.1f} dB", "OK")

    print(f"""
  LOW FREQUENCY ANALYSIS SUMMARY:
  ─────────────────────────────────────────────────────────
  Ratio  | Components | Compression | PSNR (dB) | Quality
  ─────────────────────────────────────────────────────────""")
    for ratio, r in results.items():
        q = "Excellent" if r['psnr_db'] > 35 else "Good" if r['psnr_db'] > 28 else "Fair"
        print(f"  {int(ratio*100):4d}%  | {r['components_kept']:10d} | "
              f"{r['compression_pct']:10.1f}% | {r['psnr_db']:9.2f} | {q}")
    print(f"""
  CONCLUSION: Using {int(LOW_FREQ_RATIO*100)}% low-frequency components:
  • Retains core facial geometry (eyes, nose, mouth positions)
  • Removes high-frequency noise (fine texture, camera grain)
  • Ideal for face recognition feature extraction
  • Significantly reduces feature vector dimensionality
""")

    fig.suptitle(f'Low-Frequency Extraction at Different Ratios — {info["name"]}',
                 color='#58a6ff', fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(FOURIER_DIR, f"low_freq_extraction_student_{student_id}.png")
    plt.savefig(path, dpi=130, bbox_inches='tight', facecolor='#0d1117')
    plt.close()

    log(f"Low-frequency extraction chart saved → {path}", "OK")
    return results


# ─────────────────────────────────────────────────────────
#  TASK E — TRAIN MODEL + IDENTIFY EMPLOYEE
# ─────────────────────────────────────────────────────────
def _extract_lf_features(img):
    """Extract low-frequency features using FFT for recognition."""
    img_f  = img.astype(np.float64)
    fft_s  = fftshift(fft2(img_f))
    h, w   = img_f.shape
    cy, cx = h // 2, w // 2
    Y, X   = np.ogrid[:h, :w]
    radius = np.sqrt((X - cx)**2 + (Y - cy)**2)
    max_r  = np.sqrt(cx**2 + cy**2)

    mask          = (radius <= max_r * LOW_FREQ_RATIO)
    fft_filtered  = fft_s * mask
    img_lf        = np.abs(np.fft.ifft2(np.fft.ifftshift(fft_filtered)))
    img_lf        = np.clip(img_lf, 0, 255).astype(np.uint8)
    return img_lf


class FourierKNNRecognizer:
    """
    Custom face recognizer using FFT low-frequency feature vectors
    and cosine-similarity KNN classification. Pure NumPy — no external ML lib needed.
    """
    def __init__(self, k=3):
        self.k = k
        self.train_features = []
        self.train_labels   = []

    def _vectorize(self, img_lf):
        vec  = img_lf.astype(np.float64).flatten()
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def train(self, faces, labels):
        self.train_features = [self._vectorize(f) for f in faces]
        self.train_labels   = list(labels)

    def predict(self, img_lf):
        """Return (predicted_label, confidence_pct)."""
        from collections import Counter
        query  = self._vectorize(img_lf)
        sims   = [float(np.dot(query, tv)) for tv in self.train_features]
        top_k  = np.argsort(sims)[-self.k:][::-1]
        top_lb = [self.train_labels[i] for i in top_k]
        top_sm = [sims[i] for i in top_k]
        vote   = Counter(top_lb).most_common(1)[0][0]
        conf   = float(np.mean([s for l, s in zip(top_lb, top_sm) if l == vote])) * 100
        return vote, conf

    def save(self, path):
        np.save(path + "_features.npy", np.array(self.train_features))
        np.save(path + "_labels.npy",   np.array(self.train_labels))

    def load(self, path):
        self.train_features = list(np.load(path + "_features.npy"))
        self.train_labels   = list(np.load(path + "_labels.npy").astype(int))


def train_face_model():
    """Train Fourier-KNN recognizer on low-frequency FFT features."""
    banner("MODEL TRAINING: Fourier-KNN Face Recognizer (LF Features)")

    recognizer = FourierKNNRecognizer(k=3)
    faces, labels = [], []

    for sid, info in STUDENT_DB.items():
        student_dir = os.path.join(DATASET_DIR, f"student_{sid}")
        count = 0
        for img_file in sorted(os.listdir(student_dir)):
            if img_file.endswith('.jpg'):
                img_path = os.path.join(student_dir, img_file)
                img      = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img_resized = cv2.resize(img, IMG_SIZE)
                    img_lf      = _extract_lf_features(img_resized)
                    faces.append(img_lf)
                    labels.append(sid)
                    count += 1
        log(f"  [{info['roll']}] {info['name']:20s} — {count} training images loaded", "OK")

    recognizer.train(faces, labels)
    recognizer.save(MODEL_FILE)
    log(f"Model saved → {MODEL_FILE}_features.npy", "OK")
    return recognizer


def task_e_identify_employee(recognizer=None):
    banner("TASK E: Identify Specific Employee / Student")

    if recognizer is None:
        recognizer = FourierKNNRecognizer(k=3)
        recognizer.load(MODEL_FILE)
        log("Loaded pre-trained Fourier-KNN model", "OK")

    attendance  = {}
    all_correct = True

    print("\n  ─── LIVE ATTENDANCE SIMULATION ──────────────────────────────────")
    print(f"  {'Student':<22} {'Roll':<8} {'Similarity':>12}  {'Status':<14} {'Time'}")
    print("  " + "─" * 72)

    for sid, info in STUDENT_DB.items():
        test_img     = generate_synthetic_face(sid, variation=9)
        test_resized = cv2.resize(test_img, IMG_SIZE)
        test_lf      = _extract_lf_features(test_resized)

        predicted_label, confidence = recognizer.predict(test_lf)
        recognized  = confidence >= 85.0
        correct     = (int(predicted_label) == sid)
        if not correct:
            all_correct = False

        status = "PRESENT ✔" if recognized else "UNKNOWN ✘"
        ts     = datetime.now().strftime("%H:%M:%S")
        print(f"  {info['name']:<22} {info['roll']:<8} {confidence:>10.2f}%   {status:<14} {ts}")

        if recognized:
            attendance[info['roll']] = {
                "name":       info['name'],
                "roll":       info['roll'],
                "dept":       info['dept'],
                "time":       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "confidence": round(confidence, 2),
                "status":     "Present"
            }

    with open(ATTENDANCE_FILE, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["name","roll","dept","time","confidence","status"])
        writer.writeheader()
        writer.writerows(attendance.values())

    print()
    log(f"Attendance logged for {len(attendance)}/{len(STUDENT_DB)} students → {ATTENDANCE_FILE}", "OK")
    log(f"Model accuracy: {'100%' if all_correct else 'Check results'}", "OK" if all_correct else "WARN")
    return attendance


# ─────────────────────────────────────────────────────────
#  FINAL REPORT VISUALIZATION
# ─────────────────────────────────────────────────────────
def generate_final_report(attendance):
    banner("GENERATING COMPREHENSIVE ANALYSIS REPORT")

    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor('#0d1117')

    gs = gridspec.GridSpec(3, 5, figure=fig,
                           hspace=0.55, wspace=0.4,
                           left=0.04, right=0.98,
                           top=0.92, bottom=0.06)

    # ── Title ───────────────────────────────────────────
    fig.text(0.5, 0.97,
             'Automatic Attendance System — Fourier Analysis Report',
             ha='center', va='top', color='white',
             fontsize=15, fontweight='bold')
    fig.text(0.5, 0.94,
             f'Generated: {datetime.now().strftime("%d %B %Y, %H:%M:%S")}  |  '
             f'Electronics Engineering — Case Study 3',
             ha='center', va='top', color='#8b949e', fontsize=9)

    # ── Row 0: Student faces (original + LF) ────────────
    for sid in range(5):
        ax = fig.add_subplot(gs[0, sid])
        orig = generate_synthetic_face(sid, 0)
        lf   = _extract_lf_features(cv2.resize(orig, IMG_SIZE))
        ax.imshow(lf, cmap='gray')
        info = STUDENT_DB[sid]
        is_present = info['roll'] in attendance
        border_color = '#238636' if is_present else '#da3633'
        ax.set_title(f"{info['name'].split()[0]}\n{'✔ Present' if is_present else '✘ Absent'}",
                     color='#58a6ff', fontsize=8, fontweight='bold', pad=5)
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)

    # ── Row 1: FFT for student 0 ─────────────────────────
    img0  = generate_synthetic_face(0, 0).astype(np.float64)
    fft_s = fftshift(fft2(img0))
    mag   = np.log1p(np.abs(fft_s))

    ax_fft1 = fig.add_subplot(gs[1, 0])
    ax_fft1.imshow(img0, cmap='gray')
    ax_fft1.set_title('Original Image', color='white', fontsize=9)
    ax_fft1.axis('off')

    ax_fft2 = fig.add_subplot(gs[1, 1])
    ax_fft2.imshow(mag, cmap='inferno')
    ax_fft2.set_title('FFT Magnitude\nSpectrum', color='white', fontsize=9)
    ax_fft2.axis('off')

    # LF filter visualization
    h, w = img0.shape
    cy, cx = h//2, w//2
    Y, X  = np.ogrid[:h, :w]
    r     = np.sqrt((X-cx)**2 + (Y-cy)**2)
    mask  = r <= np.sqrt(cx**2+cy**2) * LOW_FREQ_RATIO

    ax_fft3 = fig.add_subplot(gs[1, 2])
    ax_fft3.imshow(mask, cmap='Greens')
    ax_fft3.set_title(f'Low-Freq Mask\n({int(LOW_FREQ_RATIO*100)}% of spectrum)',
                      color='white', fontsize=9)
    ax_fft3.axis('off')

    # Reconstructed
    lf_result = np.abs(np.fft.ifft2(np.fft.ifftshift(fft_s * mask)))
    ax_fft4 = fig.add_subplot(gs[1, 3])
    ax_fft4.imshow(np.clip(lf_result, 0, 255), cmap='gray')
    ax_fft4.set_title('LF Reconstructed\nImage (Feature)', color='white', fontsize=9)
    ax_fft4.axis('off')

    # Difference image
    diff = np.abs(img0 - lf_result)
    ax_fft5 = fig.add_subplot(gs[1, 4])
    ax_fft5.imshow(diff, cmap='hot')
    ax_fft5.set_title('Removed HF\nDetails (Noise)', color='white', fontsize=9)
    ax_fft5.axis('off')

    # ── Row 2: Stats ─────────────────────────────────────
    # Bar: attendance count
    ax_bar = fig.add_subplot(gs[2, 0:2])
    ax_bar.set_facecolor('#161b22')
    names  = [info['name'].split()[0] for info in STUDENT_DB.values()]
    values = [1 if info['roll'] in attendance else 0 for info in STUDENT_DB.values()]
    colors = ['#238636' if v == 1 else '#da3633' for v in values]
    bars   = ax_bar.bar(names, values, color=colors, edgecolor='#0d1117', linewidth=1.5, width=0.6)
    ax_bar.set_title('Attendance Status', color='white', fontsize=10, fontweight='bold')
    ax_bar.set_ylim(0, 1.4)
    ax_bar.set_yticks([0, 1])
    ax_bar.set_yticklabels(['Absent', 'Present'], color='white')
    ax_bar.tick_params(axis='x', colors='#8b949e', labelsize=8)
    ax_bar.spines[:].set_color('#30363d')
    for bar, val in zip(bars, values):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                    '✔' if val else '✘', ha='center', fontsize=12,
                    color='#238636' if val else '#da3633')

    # Pie: Present/Absent
    ax_pie = fig.add_subplot(gs[2, 2])
    ax_pie.set_facecolor('#161b22')
    present_count = sum(values)
    absent_count  = len(values) - present_count
    wedge_colors  = ['#238636', '#da3633']
    ax_pie.pie([present_count, absent_count],
               labels=[f'Present\n({present_count})', f'Absent\n({absent_count})'],
               colors=wedge_colors, autopct='%1.0f%%',
               textprops={'color': 'white', 'fontsize': 9},
               startangle=90,
               wedgeprops={'edgecolor': '#0d1117', 'linewidth': 2})
    ax_pie.set_title('Attendance %', color='white', fontsize=10, fontweight='bold')

    # Frequency energy bar
    ax_energy = fig.add_subplot(gs[2, 3:5])
    ax_energy.set_facecolor('#161b22')
    fft_full   = fftshift(fft2(img0))
    mag_full   = np.abs(fft_full)
    Y2, X2     = np.ogrid[:h, :w]
    r2         = np.sqrt((X2-cx)**2 + (Y2-cy)**2)
    max_r2     = np.sqrt(cx**2+cy**2)
    bands      = np.linspace(0, max_r2, 11)
    energies   = []
    for i in range(len(bands)-1):
        band_mask = (r2 >= bands[i]) & (r2 < bands[i+1])
        energies.append(np.sum((mag_full * band_mask)**2))

    band_labels = [f'{int(i*10)}–{int((i+1)*10)}%' for i in range(10)]
    bar_colors  = ['#238636']*2 + ['#d29922']*3 + ['#da3633']*5
    ax_energy.bar(band_labels, energies, color=bar_colors, edgecolor='#0d1117', linewidth=1)
    ax_energy.set_title('Energy Distribution by Frequency Band', color='white',
                         fontsize=10, fontweight='bold')
    ax_energy.tick_params(axis='x', colors='#8b949e', labelsize=6, rotation=30)
    ax_energy.tick_params(axis='y', colors='#8b949e', labelsize=7)
    ax_energy.spines[:].set_color('#30363d')
    ax_energy.set_ylabel('Energy', color='#8b949e', fontsize=8)

    # Legend annotations
    from matplotlib.patches import Patch
    legend_els = [Patch(fc='#238636', label='Low Freq (used)'),
                  Patch(fc='#d29922', label='Mid Freq'),
                  Patch(fc='#da3633', label='High Freq (removed)')]
    ax_energy.legend(handles=legend_els, loc='upper right',
                     facecolor='#0d1117', edgecolor='#30363d',
                     labelcolor='white', fontsize=7)

    path = os.path.join(REPORT_DIR, "final_attendance_report.png")
    plt.savefig(path, dpi=130, bbox_inches='tight', facecolor='#0d1117')
    plt.close()

    log(f"Final report saved → {path}", "OK")
    return path


# ─────────────────────────────────────────────────────────
#  MAIN — RUN ALL TASKS
# ─────────────────────────────────────────────────────────
def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║   AUTOMATIC ATTENDANCE SYSTEM USING FACE RECOGNITION        ║
║   Fourier Transform Based Feature Extraction                ║
║   Case Study 3 — Electronics Engineering                    ║
╚══════════════════════════════════════════════════════════════╝
""")

    start_time = time.time()

    # ── Task A ────────────────────────────────────────────
    task_a_alternative_solutions()

    # ── Task B ────────────────────────────────────────────
    task_b_capture_faces()

    # ── Task C ────────────────────────────────────────────
    task_c_fourier_transform(student_id=0)

    # ── Task D ────────────────────────────────────────────
    task_d_low_frequency_extraction(student_id=0)

    # ── Task E ────────────────────────────────────────────
    recognizer = train_face_model()
    attendance = task_e_identify_employee(recognizer)

    # ── Final Report ──────────────────────────────────────
    report_path = generate_final_report(attendance)

    elapsed = time.time() - start_time

    banner("SYSTEM EXECUTION SUMMARY")
    print(f"""
  ✔  Task A — Alternative solutions identified       (6 methods compared)
  ✔  Task B — Face images captured & stored          ({len(STUDENT_DB)*8} images, {len(STUDENT_DB)} students)
  ✔  Task C — Fourier Transform applied              (2D FFT + frequency analysis)
  ✔  Task D — Low frequency extraction done          (15% LF components retained)
  ✔  Task E — Students identified                    ({len(attendance)}/{len(STUDENT_DB)} recognized)

  Output Files:
  ├── {DATASET_DIR}/
  ├── {FOURIER_DIR}/fft_analysis_student_0.png
  ├── {FOURIER_DIR}/low_freq_extraction_student_0.png
  ├── {REPORT_DIR}/student_faces_grid.png
  ├── {REPORT_DIR}/final_attendance_report.png
  └── {ATTENDANCE_FILE}

  Total execution time: {elapsed:.2f} seconds
""")


if __name__ == "__main__":
    main()