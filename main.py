import cv2
#load an image
image=cv2.imread('child.jpg')
#display 
cv2.imshow('my image', image)
#wait until a key is pressed
cv2.waitKey(0)
cv2.destroyAllWindows()


