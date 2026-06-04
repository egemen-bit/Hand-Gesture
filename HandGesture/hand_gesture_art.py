"""
Hand Gesture Art - El hareketleriyle şekil çizme uygulaması
Kamera açıldığında el iskeletini gösterir ve belirli jestlerde şekiller çizer.
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time

# ─── MediaPipe kurulumu ───────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# ─── Renkler (BGR) ───────────────────────────────────────────────────────────
COLORS = {
    "bg":          (15, 10, 25),
    "panel_bg":    (25, 20, 40),
    "accent":      (180, 100, 255),
    "accent2":     (100, 220, 255),
    "white":       (240, 235, 255),
    "gray":        (100, 95, 120),
    "skeleton":    (120, 255, 180),
    "joint":       (60, 210, 130),

    # Şekil renkleri
    "circle":      (0, 200, 255),
    "star":        (0, 180, 255),
    "heart":       (80, 80, 255),
    "triangle":    (0, 255, 160),
    "lightning":   (0, 220, 255),
    "diamond":     (255, 160, 0),
    "spiral":      (255, 100, 200),
    "peace":       (100, 255, 100),
}

# ─── Parmak landmark indeksleri ──────────────────────────────────────────────
FINGER_TIPS   = [4, 8, 12, 16, 20]
FINGER_BASES  = [2, 5, 9, 13, 17]
FINGER_MID    = [3, 7, 11, 15, 19]

# ─── Yardımcı fonksiyonlar ────────────────────────────────────────────────────

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def lm_px(lm, w, h):
    return (int(lm.x * w), int(lm.y * h))

def finger_up(lms, idx, w, h):
    """Parmak açık mı?"""
    tip = lm_px(lms[FINGER_TIPS[idx]], w, h)
    pip = lm_px(lms[FINGER_BASES[idx]], w, h)
    if idx == 0:  # Başparmak
        mcp = lm_px(lms[2], w, h)
        return tip[0] > mcp[0] if lms[0].x < lms[17].x else tip[0] < mcp[0]
    return tip[1] < pip[1]

def fingers_state(lms, w, h):
    return [finger_up(lms, i, w, h) for i in range(5)]

# ─── Jest tespiti ─────────────────────────────────────────────────────────────

def detect_gesture(lms, w, h):
    fs = fingers_state(lms, w, h)
    thumb, index, middle, ring, pinky = fs

    wrist    = lm_px(lms[0], w, h)
    tip_idx  = lm_px(lms[8], w, h)
    tip_mid  = lm_px(lms[12], w, h)
    tip_thu  = lm_px(lms[4], w, h)
    tip_ring = lm_px(lms[16], w, h)
    tip_pin  = lm_px(lms[20], w, h)

    # ✊ Yumruk → Daire
    if not any(fs):
        return "circle", wrist

    # 🖐️ Açık el → Yıldız
    if all(fs):
        return "star", lm_px(lms[9], w, h)

    # ☝️ Sadece işaret parmağı → Şimşek
    if index and not middle and not ring and not pinky:
        return "lightning", lm_px(lms[9], w, h)

    # ✌️ Barış işareti → Kalp
    if index and middle and not ring and not pinky:
        mid = ((tip_idx[0]+tip_mid[0])//2, (tip_idx[1]+tip_mid[1])//2)
        return "heart", mid

    # 🤟 ILY → Spiral
    if thumb and index and pinky and not middle and not ring:
        mid = lm_px(lms[9], w, h)
        return "spiral", mid

    # 🤙 Şaka → Elmas
    if thumb and pinky and not index and not middle and not ring:
        mid = lm_px(lms[9], w, h)
        return "diamond", mid

    # 👌 OK işareti → Üçgen
    if dist(tip_thu, tip_idx) < 40 and middle and ring and pinky:
        return "triangle", lm_px(lms[9], w, h)

    # ✋ 4 parmak (başparmak kapalı) → Barış
    if not thumb and index and middle and ring and pinky:
        return "peace", lm_px(lms[9], w, h)

    return None, None

# ─── Şekil çizicileri ─────────────────────────────────────────────────────────

def draw_circle(canvas, cx, cy, t):
    r = int(60 + 15 * math.sin(t * 3))
    color = COLORS["circle"]
    # Parlak dış
    cv2.circle(canvas, (cx, cy), r + 8, (*color[:2], 60), 3)
    cv2.circle(canvas, (cx, cy), r,     color, 3)
    cv2.circle(canvas, (cx, cy), r - 12, (*color[:2], 120), 2)
    # İç nokta
    cv2.circle(canvas, (cx, cy), 5, COLORS["white"], -1)


def draw_star(canvas, cx, cy, t):
    color = COLORS["star"]
    angle_offset = t * 1.5
    pts_outer, pts_inner = [], []
    n = 5
    for i in range(n):
        a_o = math.pi/2 + 2*math.pi*i/n + angle_offset
        a_i = a_o + math.pi/n
        pts_outer.append((int(cx + 70*math.cos(a_o)), int(cy - 70*math.sin(a_o))))
        pts_inner.append((int(cx + 30*math.cos(a_i)), int(cy - 30*math.sin(a_i))))

    star_pts = []
    for o, i in zip(pts_outer, pts_inner):
        star_pts.append(o)
        star_pts.append(i)

    pts = np.array(star_pts, dtype=np.int32)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], (*color, 80))
    cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0, canvas)
    cv2.polylines(canvas, [pts], True, color, 2)


def draw_heart(canvas, cx, cy, t):
    color = COLORS["heart"]
    scale = 0.7 + 0.1 * math.sin(t * 4)
    pts = []
    for deg in range(0, 360, 5):
        rad = math.radians(deg)
        x = 16 * (math.sin(rad) ** 3)
        y = -(13*math.cos(rad) - 5*math.cos(2*rad) - 2*math.cos(3*rad) - math.cos(4*rad))
        pts.append((int(cx + x * 4 * scale), int(cy + y * 4 * scale)))
    pts = np.array(pts, dtype=np.int32)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, 0.5, canvas, 0.5, 0, canvas)
    cv2.polylines(canvas, [pts], True, COLORS["white"], 2)


def draw_triangle(canvas, cx, cy, t):
    color = COLORS["triangle"]
    angle = t * 2
    r = 65
    pts = []
    for i in range(3):
        a = angle + 2 * math.pi * i / 3 - math.pi/2
        pts.append((int(cx + r*math.cos(a)), int(cy + r*math.sin(a))))
    pts = np.array(pts, dtype=np.int32)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], (*color, 60))
    cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0, canvas)
    cv2.polylines(canvas, [pts], True, color, 3)


def draw_lightning(canvas, cx, cy, t):
    color = COLORS["lightning"]
    flicker = int(5 * math.sin(t * 10))
    bolt = [
        (cx + 15 + flicker, cy - 70),
        (cx - 5,            cy - 10),
        (cx + 20,           cy - 10),
        (cx - 20 + flicker, cy + 70),
        (cx + 5,            cy + 15),
        (cx - 15,           cy + 15),
    ]
    pts = np.array(bolt, dtype=np.int32)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)
    cv2.polylines(canvas, [pts], True, COLORS["white"], 2)


def draw_diamond(canvas, cx, cy, t):
    color = COLORS["diamond"]
    r = 55 + int(8 * math.sin(t * 3))
    pts = np.array([
        (cx,      cy - r),
        (cx + r//2, cy),
        (cx,      cy + r),
        (cx - r//2, cy),
    ], dtype=np.int32)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)
    cv2.polylines(canvas, [pts], True, COLORS["white"], 2)
    # İç çizgiler
    cv2.line(canvas, (cx - r//2, cy), (cx + r//2, cy), COLORS["white"], 1)
    cv2.line(canvas, (cx, cy - r), (cx, cy + r), COLORS["white"], 1)


def draw_spiral(canvas, cx, cy, t):
    color = COLORS["spiral"]
    prev = None
    for i in range(200):
        angle = 0.15 * i + t * 2
        r = 2 + 0.35 * i
        x = int(cx + r * math.cos(angle))
        y = int(cy + r * math.sin(angle))
        if prev and r < 80:
            alpha = int(255 * (i / 200))
            cv2.line(canvas, prev, (x, y), color, 2)
        prev = (x, y)


def draw_peace(canvas, cx, cy, t):
    color = COLORS["peace"]
    r = 60
    pulse = int(5 * math.sin(t * 3))
    cv2.circle(canvas, (cx, cy), r + pulse, color, 3)
    # Dikey çizgi
    cv2.line(canvas, (cx, cy - r - pulse), (cx, cy + r + pulse), color, 3)
    # Sol alt
    angle1 = math.radians(210)
    cv2.line(canvas, (cx, cy),
             (int(cx + (r+pulse)*math.cos(angle1)), int(cy - (r+pulse)*math.sin(angle1))), color, 3)
    # Sağ alt
    angle2 = math.radians(330)
    cv2.line(canvas, (cx, cy),
             (int(cx + (r+pulse)*math.cos(angle2)), int(cy - (r+pulse)*math.sin(angle2))), color, 3)


SHAPE_DRAWERS = {
    "circle":    draw_circle,
    "star":      draw_star,
    "heart":     draw_heart,
    "triangle":  draw_triangle,
    "lightning": draw_lightning,
    "diamond":   draw_diamond,
    "spiral":    draw_spiral,
    "peace":     draw_peace,
}

# ─── Kılavuz paneli ───────────────────────────────────────────────────────────

GUIDE = [
    ("✊", "Yumruk",        "Daire",    "circle"),
    ("🖐️", "Açık El",      "Yıldız",   "star"),
    ("☝️", "İşaret Parmağı","Şimşek",  "lightning"),
    ("✌️", "Barış",         "Kalp",     "heart"),
    ("👌", "OK İşareti",    "Üçgen",    "triangle"),
    ("🤙", "Şaka",          "Elmas",    "diamond"),
    ("🤟", "ILY",           "Spiral",   "spiral"),
    ("✋", "4 Parmak",      "Barış ☮",  "peace"),
]

SHAPE_LABELS_TR = {
    "circle":    "DAİRE",
    "star":      "YILDIZ",
    "heart":     "KALP",
    "triangle":  "ÜÇGEN",
    "lightning": "ŞİMŞEK",
    "diamond":   "ELMAS",
    "spiral":    "SPİRAL",
    "peace":     "BARIŞ",
}

def draw_guide_panel(panel, active_shape, t):
    panel[:] = (22, 17, 38)
    h, w = panel.shape[:2]

    # Başlık
    cv2.rectangle(panel, (0, 0), (w, 50), (40, 30, 70), -1)
    cv2.putText(panel, "KULLANIM KILAVUZU", (10, 32),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, COLORS["accent"], 1)

    # Alt çizgi
    cv2.line(panel, (0, 50), (w, 50), COLORS["accent"], 1)

    row_h = (h - 55) // len(GUIDE)

    for i, (emoji, gesture, shape_tr, shape_key) in enumerate(GUIDE):
        y = 55 + i * row_h
        is_active = shape_key == active_shape

        # Aktif satır vurgusu
        if is_active:
            alpha = 0.5 + 0.3 * math.sin(t * 6)
            overlay = panel.copy()
            cv2.rectangle(overlay, (0, y), (w, y + row_h - 2), (70, 30, 120), -1)
            cv2.addWeighted(overlay, alpha, panel, 1 - alpha, 0, panel)
            cv2.rectangle(panel, (0, y), (3, y + row_h - 2), COLORS["accent"], -1)

        # Renk göstergesi
        color = COLORS.get(shape_key, COLORS["white"])
        cv2.circle(panel, (18, y + row_h//2), 7, color, -1)

        # Gesture ismi
        cv2.putText(panel, gesture, (32, y + row_h//2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    COLORS["white"] if is_active else COLORS["gray"], 1)

        # Ok
        cv2.putText(panel, "->", (32, y + row_h//2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLORS["gray"], 1)

        # Şekil adı
        cv2.putText(panel, shape_tr, (60, y + row_h//2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    color if is_active else COLORS["gray"], 1)

        # Ayırıcı
        if i < len(GUIDE) - 1:
            cv2.line(panel, (8, y + row_h - 1), (w - 8, y + row_h - 1), (45, 35, 65), 1)

    # Alt bilgi
    cv2.line(panel, (0, h - 40), (w, h - 40), COLORS["accent"], 1)
    cv2.putText(panel, "Eli kameraya gosterin", (8, h - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLORS["gray"], 1)

# ─── Kamera tarayıcı ─────────────────────────────────────────────────────────

def find_cameras(max_test=6):
    """Kullanılabilir kameraları tespit et."""
    cameras = []
    for i in range(max_test):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                cameras.append(i)
            cap.release()
    return cameras

def camera_select_screen(cameras):
    """Kamera seçim ekranı — ok tuşları + Enter."""
    if len(cameras) == 1:
        return cameras[0]

    PANEL_W, PANEL_H = 500, 400
    selected = 0
    window = "Kamera Secimi"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, PANEL_W, PANEL_H)

    # Önizleme karelerini al
    previews = {}
    for idx in cameras:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                previews[idx] = cv2.resize(frame, (120, 80))
            cap.release()

    while True:
        canvas = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
        canvas[:] = (22, 17, 38)

        # Başlık
        cv2.rectangle(canvas, (0, 0), (PANEL_W, 55), (40, 30, 70), -1)
        cv2.putText(canvas, "KAMERA SEC", (20, 35),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (180, 100, 255), 2)
        cv2.putText(canvas, "Yukari/Asagi: Sec  |  Enter: Onayla", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (100, 95, 120), 1)

        for i, cam_idx in enumerate(cameras):
            y = 70 + i * 100
            is_sel = (i == selected)

            # Seçili satır vurgusu
            if is_sel:
                cv2.rectangle(canvas, (5, y - 5), (PANEL_W - 5, y + 88), (70, 30, 120), -1)
                cv2.rectangle(canvas, (5, y - 5), (PANEL_W - 5, y + 88), (180, 100, 255), 2)

            # Önizleme
            if cam_idx in previews:
                prev = previews[cam_idx]
                canvas[y:y+80, 15:135] = prev
                cv2.rectangle(canvas, (15, y), (135, y+80),
                              (180, 100, 255) if is_sel else (100, 95, 120), 1)

            # Etiket
            label = f"Kamera {cam_idx}"
            cv2.putText(canvas, label, (150, y + 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65,
                        (240, 235, 255) if is_sel else (100, 95, 120), 1)
            cv2.putText(canvas, f"Indeks: {cam_idx}", (150, y + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 95, 120), 1)

        cv2.imshow(window, canvas)
        key = cv2.waitKey(50) & 0xFF

        if key in (82, ord('w')):   # Yukarı
            selected = (selected - 1) % len(cameras)
        elif key in (84, ord('s')): # Aşağı
            selected = (selected + 1) % len(cameras)
        elif key in (13, ord(' ')): # Enter veya Boşluk
            break
        elif key in (27, ord('q')): # ESC
            cv2.destroyWindow(window)
            return None

    cv2.destroyWindow(window)
    return cameras[selected]

# ─── Ana döngü ────────────────────────────────────────────────────────────────

def main():
    # Kameraları tara
    print("Kameralar taranıyor...")
    cameras = find_cameras()

    if not cameras:
        print("Hiç kamera bulunamadı!")
        return

    print(f"{len(cameras)} kamera bulundu: {cameras}")

    # Kamera seç
    cam_idx = camera_select_screen(cameras)
    if cam_idx is None:
        return

    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Kamera {cam_idx} açılamadı!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 854)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    PANEL_W   = 230
    CAM_W     = 854
    CAM_H     = 480
    WIN_W     = CAM_W + PANEL_W
    WIN_H     = CAM_H
    WINDOW    = "Hand Gesture Art  |  Cikiş: Q"

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, WIN_W, WIN_H)

    hands = mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    # Şekil efekt durumu
    current_shape   = None
    shape_cx        = 0
    shape_cy        = 0
    shape_hold_time = 0.0
    HOLD_THRESH     = 0.3  # saniye, şeklin görünmesi için

    start_time = time.time()

    # Özel iskelet çizim stili
    skeleton_style = mp_drawing.DrawingSpec(color=COLORS["skeleton"], thickness=2, circle_radius=3)
    joint_style    = mp_drawing.DrawingSpec(color=COLORS["joint"],    thickness=2, circle_radius=4)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (CAM_W, CAM_H))

        t = time.time() - start_time

        # Arka plan karartma (kamera üzerine hafif overlay)
        dark = np.zeros_like(frame)
        cv2.addWeighted(frame, 0.75, dark, 0.25, 0, frame)

        # MediaPipe işleme
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        canvas = frame.copy()
        detected_gesture = None
        detected_cx = shape_cx
        detected_cy = shape_cy

        if result.multi_hand_landmarks:
            for hand_lms in result.multi_hand_landmarks:
                # İskelet çiz
                mp_drawing.draw_landmarks(
                    canvas, hand_lms,
                    mp_hands.HAND_CONNECTIONS,
                    joint_style,
                    skeleton_style,
                )

                # Jest tespit
                gesture, center = detect_gesture(hand_lms.landmark, CAM_W, CAM_H)
                if gesture:
                    detected_gesture = gesture
                    if center:
                        detected_cx, detected_cy = center

        # Şekil tutma mantığı
        if detected_gesture:
            if detected_gesture == current_shape:
                shape_hold_time += 1/30
            else:
                current_shape   = detected_gesture
                shape_hold_time = 0
                shape_cx        = detected_cx
                shape_cy        = detected_cy
        else:
            shape_hold_time = max(0, shape_hold_time - 0.05)
            if shape_hold_time == 0:
                current_shape = None

        # Şekli çiz (yeterince tutulduysa)
        if current_shape and shape_hold_time > HOLD_THRESH:
            # Şekil etrafında parıltı
            cx, cy = shape_cx, shape_cy
            glow = np.zeros_like(canvas)
            color = COLORS.get(current_shape, COLORS["white"])
            cv2.circle(glow, (cx, cy), 90, color, -1)
            cv2.GaussianBlur(glow, (61, 61), 30, glow)
            cv2.addWeighted(canvas, 1.0, glow, 0.18, 0, canvas)

            # Şekli çiz
            SHAPE_DRAWERS[current_shape](canvas, cx, cy, t)

            # Şekil adı etiketi
            label = SHAPE_LABELS_TR[current_shape]
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
            lx = cx - tw // 2
            ly = cy - 100
            cv2.rectangle(canvas, (lx-8, ly-th-6), (lx+tw+8, ly+4), (20, 15, 35), -1)
            cv2.putText(canvas, label, (lx, ly), cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2)

        # Üst bilgi çubuğu
        cv2.rectangle(canvas, (0, 0), (CAM_W, 38), (20, 15, 35), -1)
        cv2.line(canvas, (0, 38), (CAM_W, 38), COLORS["accent"], 1)
        status = f"Jest: {SHAPE_LABELS_TR.get(current_shape,'—')}" if current_shape else "El gösterin..."
        cv2.putText(canvas, "HAND GESTURE ART", (10, 26),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, COLORS["accent"], 1)
        cv2.putText(canvas, status, (CAM_W - 260, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS["accent2"], 1)

        # Kılavuz paneli
        panel = np.zeros((WIN_H, PANEL_W, 3), dtype=np.uint8)
        draw_guide_panel(panel, current_shape, t)

        # Birleştir
        combined = np.hstack([canvas, panel])

        cv2.imshow(WINDOW, combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    hands.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Uygulama kapatıldı.")


if __name__ == "__main__":
    main()