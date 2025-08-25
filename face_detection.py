import cv2
#haar cascade load for face detecting
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
#loading iamge
image=cv2.imread('child.jpg')
#convertion to grayscale
gray=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

#face detecting
faces=face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=7, minSize=(40,40))

#drawing rectangle around detected  faces
for(x,y,w,h) in faces:
    cv2.rectangle(image, (x,y), (x+w, y+h), (255,0,0), 2)

    cv2.imshow('Detected faces: ',image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()