import cv2
import mediapipe as mp

# ================= MediaPipe Face Mesh setup =================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)  # refine_landmarks=True gives eye landmarks
mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0,255,0))

# ================= Start Webcam =================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Color conversion
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Face Mesh detection
    results = face_mesh.process(frame_rgb)
    
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Draw face mesh
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec
            )

            # Draw eyes separately (left & right iris)
            for idx in mp_face_mesh.FACEMESH_LEFT_IRIS:
                x = int(face_landmarks.landmark[idx[0]].x * frame.shape[1])
                y = int(face_landmarks.landmark[idx[0]].y * frame.shape[0])
                cv2.circle(frame, (x, y), 2, (0, 0, 255), -1)

            for idx in mp_face_mesh.FACEMESH_RIGHT_IRIS:
                x = int(face_landmarks.landmark[idx[0]].x * frame.shape[1])
                y = int(face_landmarks.landmark[idx[0]].y * frame.shape[0])
                cv2.circle(frame, (x, y), 2, (0, 0, 255), -1)

    cv2.imshow("Face + Eye Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Press ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
