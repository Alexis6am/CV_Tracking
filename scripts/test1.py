import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt
cap = cv.VideoCapture("../videos/test2.mp4")

ret, frame = cap.read()
bbox = cv.selectROI('select', frame, False)

x, y, w, h = bbox

roi = frame[y:y+h, x:x+w]

lower_red1 = np.array([0, 120, 40])
upper_red1 = np.array([10, 255, 255])

lower_red2 = np.array([170, 120, 40])
upper_red2 = np.array([179, 255, 255])


hsv_roi = cv.cvtColor(roi, cv.COLOR_BGR2HSV)

mask = cv.bitwise_or(   #either one is 255 or 0 it is.
    cv.inRange(hsv_roi, lower_red1, upper_red1), #makes a mask (0 or 255) out of all the numbers that were passed
    cv.inRange(hsv_roi, lower_red2, upper_red2), #same here
)
roi_hist = cv.calcHist([hsv_roi], [0], mask, [180], [0, 180])
roi_hist2 = roi_hist.copy().reshape(1,-1)

cv.normalize(roi_hist, roi_hist, 0, 255, cv.NORM_MINMAX) #everything gets normalized 
roi_histNorm = roi_hist.reshape(1,-1)
term_crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 1) #The criteria that will be used insie of MeanShift
#COUNT: stop after at most 10 iterations
#EPS: stop when the window moves less than about 1 pixel
# Claude said: Keep iterating until the window 
# barely moves (less than 1 pixel), 
# OR until you've performed 10 iterations. Whichever happens first. 

plt.figure(figsize=(12, 4))
plt.subplot(121)
plt.title('Raw histogram')
plt.imshow(roi_hist2, aspect="auto", extent=[0, 180, 0, 1])
plt.xlabel('Hue')
plt.yticks([])
plt.colorbar(label='pixels')


plt.subplot(122)
plt.title('Normalized histogram')
plt.imshow(roi_histNorm, aspect="auto")
plt.xlabel("Hue")
plt.yticks([])
plt.colorbar(label='relative frequency (0-255)')
plt.suptitle("Using ranges of color", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()


track_window = bbox #gets the tuple out of this
print(track_window)
while True:
    ret, frame = cap.read() #current frame and if it was able to be read
    if not ret:
        break #break if no more frames or if frame couldn't be read

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV) #frame to hsv
    dst = cv.calcBackProject([hsv], [0], roi_hist, [0, 180], 1) #No idea

    frame_mask = cv.bitwise_or(
        cv.inRange(hsv, lower_red1, upper_red1),
        cv.inRange(hsv, lower_red2, upper_red2),
    )
    dst = cv.bitwise_and(dst, frame_mask)

    _, track_window = cv.meanShift(dst, track_window, term_crit) #runs from right to left 

    x, y, w, h = track_window
    cv.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv.imshow("MINE NOT GFG", frame)

    if cv.waitKey(30) & 0xFF == 27:
        break
