import cv2

def main():
    # Haar Cascade load from built-in path of OpenCV
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    if face_cascade.empty():
        raise RuntimeError("Face cascade is not loaded properly. Check whether OpenCV is installed or not.")

    # open webcam , here 0 means it will open device's default camera
    live = cv2.VideoCapture(0)

    # resolution setting
    live.set(cv2.CAP_PROP_FRAME_WIDTH,  1000)
    live.set(cv2.CAP_PROP_FRAME_HEIGHT, 500)

    if not live.isOpened():
        raise RuntimeError(" Default camera has not been opened.")

    print("Press 'q' to quit")

    while True:
        ret, frame = live.read()
        if not ret:
            print("Frame is unreadable. Please check connection.")
            break

        # grayscale conversion
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # face detection
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,      # মুখের সাইজ স্কেলে কত দ্রুত কমবে
            minNeighbors=5,       # ফালস পজিটিভ কমাতে নেবারস
            minSize=(60, 60)      # মিনিমাম ফেস সাইজ (পিক্সেল)
        )

        # rectangle drawing around faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Face", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        # output showing
        cv2.imshow("Live Face Detection - Press 'q' to quit", frame)

        # 'q' to break the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # resource cleanup
    live.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
        main()       


