import cv2 as cv 
from pathlib import Path 

#remember /video makes it an absolute path, C:\video
videos_dir = Path("Video")
videos_list = list(videos_dir.iterdir())

cap = cv.VideoCapture(str(videos_list[0]))

success,img = cap.read()
bbox = cv.selectROI('select', img, False)

x, y, w, h = bbox

roi = img[y:y+h, x:x+w]


while True:
    success,img = cap.read()
    if not success or img is None:
        break

    cv.imshow("Ima2323qge", img)
    cv.waitKey(1)