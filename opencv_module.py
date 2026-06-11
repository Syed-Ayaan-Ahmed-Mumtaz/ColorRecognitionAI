import cv2
import numpy as np

# IMPORTING MODELS
from supervised_models import predict_knn, predict_svm
from kmeans_module import predict_kmeans

# Map algorithm name → its predict function
PREDICT_FN = {
    "KNN": predict_knn,
    "SVM": predict_svm,
    "K-Means": predict_kmeans,
}


def get_prediction(color_name: str, confidence: float, algorithm: str) -> dict:
    return {
        "color_name": str(color_name),
        "confidence": float(confidence),
        "algorithm":  str(algorithm)
    }


def extract_rgb_from_frame(frame: np.ndarray, cx: int, cy: int, box_size: int = 20) -> tuple:
    h, w = frame.shape[:2]
    x1 = max(cx - box_size, 0)
    y1 = max(cy - box_size, 0)
    x2 = min(cx + box_size, w)
    y2 = min(cy + box_size, h)

    region = frame[y1:y2, x1:x2]
    region_rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
    avg_color = region_rgb.mean(axis=(0, 1))

    return int(avg_color[0]), int(avg_color[1]), int(avg_color[2])


#  UI DRAWING HELPERS

WHITE       = (255, 255, 255)
BLACK       = (0,   0,   0)
ACCENT      = (0,   200, 255)
GREEN       = (0,   230, 100)
DARK_PANEL  = (20,  20,  20)
GRAY        = (160, 160, 160)


def draw_semi_transparent_panel(frame, x, y, w, h, color=DARK_PANEL, alpha=0.65):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_info_panel(frame, color_name, r, g, b, confidence, algorithm):
    frame_h, frame_w = frame.shape[:2]

    panel_x = 18
    panel_y = frame_h - 185
    panel_width = 310
    panel_height = 167

    draw_semi_transparent_panel(frame, panel_x, panel_y, panel_width, panel_height)

    cv2.line(frame,
             (panel_x, panel_y),
             (panel_x + panel_width, panel_y),
             ACCENT, 2)

    font = cv2.FONT_HERSHEY_DUPLEX
    font_small = cv2.FONT_HERSHEY_SIMPLEX
    tx = panel_x + 14

    # Row 1: Algorithm
    cv2.putText(frame, "ALGORITHM",
                (tx, panel_y + 22), font_small, 0.42, GRAY, 1, cv2.LINE_AA)
    cv2.putText(frame, algorithm,
                (tx + 110, panel_y + 22), font, 0.52, ACCENT, 1, cv2.LINE_AA)

    cv2.line(frame,
             (panel_x + 10,               panel_y + 30),
             (panel_x + panel_width - 10, panel_y + 30),
             (60, 60, 60), 1)

    # Row 2: Color Name
    cv2.putText(frame, "COLOR",
                (tx, panel_y + 60), font_small, 0.42, GRAY, 1, cv2.LINE_AA)
    cv2.putText(frame, color_name,
                (tx + 110, panel_y + 60), font, 0.65, WHITE, 1, cv2.LINE_AA)

    # Row 3: Confidence
    cv2.putText(frame, "CONFIDENCE",
                (tx, panel_y + 92), font_small, 0.42, GRAY, 1, cv2.LINE_AA)
    conf_text  = f"{confidence:.1f}%"
    conf_color = GREEN if confidence >= 75 else (WHITE if confidence >= 50 else GRAY)
    cv2.putText(frame, conf_text,
                (tx + 110, panel_y + 92), font, 0.62, conf_color, 1, cv2.LINE_AA)

    # Row 4: RGB values
    cv2.putText(frame, "RGB",
                (tx, panel_y + 124), font_small, 0.42, GRAY, 1, cv2.LINE_AA)
    rgb_text = f"({r},  {g},  {b})"
    cv2.putText(frame, rgb_text,
                (tx + 110, panel_y + 124), font, 0.54, WHITE, 1, cv2.LINE_AA)

    # Color swatch
    swatch_color_bgr = (b, g, r)
    swatch_x = panel_x + panel_width - 48
    swatch_y = panel_y + 44
    cv2.rectangle(frame,
                  (swatch_x, swatch_y),
                  (swatch_x + 34, swatch_y + 34),
                  swatch_color_bgr, -1)
    cv2.rectangle(frame,
                  (swatch_x, swatch_y),
                  (swatch_x + 34, swatch_y + 34),
                  WHITE, 1)

    cv2.line(frame,
             (panel_x + 10,panel_y + 132),
             (panel_x + panel_width - 10, panel_y + 132),
             (60, 60, 60), 1)

    # Row 5: Keyboard hint
    cv2.putText(frame, "[ 1 ] KNN    [ 2 ] SVM    [ 3 ] K-Means    [ Q ] Quit",
                (tx, panel_y + 152), font_small, 0.36, GRAY, 1, cv2.LINE_AA)


def draw_center_box(frame, cx, cy, box_half=60, sample_half=20):
    cv2.rectangle(frame,
                  (cx - box_half, cy - box_half),
                  (cx + box_half, cy + box_half),
                  ACCENT, 2)

    bracket_len = 14
    thickness   = 3
    corners = [
        (cx - box_half, cy - box_half),
        (cx + box_half, cy - box_half),
        (cx - box_half, cy + box_half),
        (cx + box_half, cy + box_half),
    ]
    for (bx, by) in corners:
        dx = bracket_len if bx == cx - box_half else -bracket_len
        dy = bracket_len if by == cy - box_half else -bracket_len
        cv2.line(frame, (bx, by), (bx + dx, by), WHITE, thickness)
        cv2.line(frame, (bx, by), (bx, by + dy), WHITE, thickness)

    cv2.rectangle(frame,
                  (cx - sample_half, cy - sample_half),
                  (cx + sample_half, cy + sample_half),
                  GREEN, 1)

    cross = 6
    cv2.line(frame, (cx - cross, cy), (cx + cross, cy), WHITE, 1)
    cv2.line(frame, (cx, cy - cross), (cx, cy + cross), WHITE, 1)


def draw_top_bar(frame, frame_count):
    frame_h, frame_w = frame.shape[:2]
    draw_semi_transparent_panel(frame, 0, 0, frame_w, 32, DARK_PANEL, alpha=0.55)
    cv2.putText(frame, "COLOR RECOGNITION AI  //  Real-Time Detection",
                (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ACCENT, 1, cv2.LINE_AA)
    cv2.putText(frame, f"FRAME {frame_count}",
                (frame_w - 110, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRAY, 1, cv2.LINE_AA)


#  MAIN CAMERA LOOP

ALGORITHMS   = {ord('1'): "KNN", ord('2'): "SVM", ord('3'): "K-Means"}
DEFAULT_ALGO = "KNN"

# How many frames to skip between ML predictions (keeps UI smooth)
# 0 = predict every frame, 3 = predict every 4th frame
PREDICT_EVERY_N_FRAMES = 3


def run_camera():
    """
    Main function — opens the webcam and runs the full live UI.

    Controls:
      1  →  Switch to KNN
      2  →  Switch to SVM
      3  →  Switch to K-Means
      Q  →  Quit
    """

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        print("  • Make sure your webcam is connected and not used by another app.")
        print("  • Try changing VideoCapture(0) to VideoCapture(1) if you have multiple cameras.")
        return

    print("[INFO] Webcam opened successfully.")
    print("[INFO] Controls: [1] KNN   [2] SVM   [3] K-Means   [Q] Quit")

    active_algorithm = DEFAULT_ALGO
    frame_count = 0

    # Cached prediction — updated every N frames so UI doesn't lag
    color_name = "Detecting..."
    confidence = 0.0

    while True:
        ret, frame = cap.read()

        if not ret:
            print("[ERROR] Failed to grab frame. Webcam disconnected?")
            break

        frame_count += 1

        frame_h, frame_w = frame.shape[:2]
        cx = frame_w // 2
        cy = frame_h // 2

        # Extract RGB
        R, G, B = extract_rgb_from_frame(frame, cx, cy, box_size=20)

        # Run ML prediction every N frames
        if frame_count % (PREDICT_EVERY_N_FRAMES + 1) == 0:
            try:
                predict_fn = PREDICT_FN[active_algorithm]
                result     = predict_fn((R, G, B))
                color_name = result["color_name"]
                confidence = result["confidence"]
            except Exception as e:
                # Don't crash the camera loop on a bad prediction
                color_name = "Error"
                confidence = 0.0
                print(f"[WARN] Prediction failed: {e}")

        # Draw UI
        draw_top_bar(frame, frame_count)
        draw_center_box(frame, cx, cy, box_half=60, sample_half=20)
        draw_info_panel(frame, color_name, R, G, B, confidence, active_algorithm)

        cv2.imshow("Color Recognition AI", frame)

        # Keyboard input
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q')):
            print("[INFO] Quit key pressed. Closing...")
            break

        if key in ALGORITHMS:
            new_algo = ALGORITHMS[key]
            if new_algo != active_algorithm:
                active_algorithm = new_algo
                color_name       = "Detecting..."   # reset display while new model warms up
                confidence       = 0.0
                print(f"[INFO] Algorithm switched to: {active_algorithm}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera released. Goodbye.")

if __name__ == "__main__":
    run_camera()
