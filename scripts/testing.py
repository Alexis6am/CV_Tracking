import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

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

mask = cv.bitwise_or(
    cv.inRange(hsv_roi, lower_red1, upper_red1),
    cv.inRange(hsv_roi, lower_red2, upper_red2),
)
roi_hist = cv.calcHist([hsv_roi], [0, 1], None, [30, 2], [0, 180, 0, 256])
cv.normalize(roi_hist, roi_hist, 0, 255, cv.NORM_MINMAX)
print("Biggest cell:", roi_hist.max())

print("Cells with data:", np.count_nonzero(roi_hist), "of", roi_hist.size)

plt.subplot(121)
plt.imshow(roi_hist, aspect='auto') #aspectratio and scaling for the image showed
plt.xlabel('S')
plt.ylabel('H')
plt.colorbar()

plt.subplot(122)
plt.plot(roi_hist)
plt.xlabel('H (hue)')
plt.ylabel('Normalized count (0-255)')
plt.xlim([0, 32])
plt.ylim([0, 100])
plt.show()
