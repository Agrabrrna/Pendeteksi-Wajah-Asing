import cv2

face_ref = cv2.CascadeClassifier("face_ref.xml")

if face_ref.empty():
    print("❌ File cascade tidak ditemukan")
    exit()

camera = cv2.VideoCapture(0)

def face_detection(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_ref.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )
    return faces

def draw_box(frame):
    for (x, y, w, h) in face_detection(frame):
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 5)
        cv2.putText(frame, "Waspada! Antek-Antek Asing", (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def main():
    while True:
        ret, frame = camera.read()
        if not ret:
            print("❌ Gagal membaca kamera")
            break

        draw_box(frame)
        cv2.imshow("Face Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()