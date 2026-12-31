import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from pathlib import Path

cap = cv.VideoCapture("../videos/test2.mp4")
#print(cv.__version__)
ret, frame = cap.read() #was it tracked? , numpy array that was actually retrieved
#track_window = cv.selectROI('select',frame, False) #the last one is if you want a crosshair or not (true and false)
images = Path('../Images')
#x, y, w, h = track_window
#roi = frame[y:y + h, x : x + w]  # we select only what's needed from the selection
#hsv_roi = cv.cvtColor(roi, cv.COLOR_BGR2HSV)  #to hsv so, each pixel has the values of hsv [12,100,119]
#mask = cv.inRange(hsv_roi, np.array((0., 60., 32.)),np.array((179., 255., 255)))
allImages = list( cv.cvtColor(cv.imread(str(item)), cv.COLOR_BGR2HSV) for item in images.iterdir())
allMasks = list( cv.inRange(ima, np.array((0.,60.,32.)), np.array((179.,255.,255.))) for ima in allImages)

print("shape of m: ",allMasks[0].shape, "| type: ", type([allMasks[0]]))

roi_hist = cv.calcHist([allImages[0]], [0], allMasks[0],[180], [0, 180]) #images, channels, mask, histSize (how many bins), ranges
for ima, mask in zip(allImages[1:], allMasks[1:]):
    roi_hist = cv.calcHist([ima],[0], mask,[180], [0, 180], roi_hist, True)

#roi_hist = cv.calcHist([hsv_roi], [0], mask, [180], [0, 180])
#print(roi_hist.shape, "<--here")

roi_hist2 = roi_hist.copy().reshape(1,-1)
print(roi_hist.sum())
print(sum(cv.countNonZero(m) for m in allMasks))

cv.normalize(roi_hist,roi_hist,0,255,cv.NORM_MINMAX)
roi_histNorm = roi_hist.reshape(1,-1)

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

plt.tight_layout()
plt.show()

criteria = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 1,10) #for the two numbers: maxCount, Epsilon
while(True):
    ret, frame = cap.read()
    if ret is False:
        break

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    backproj = cv.calcBackProject([hsv], [0], roi_hist, [0,1], scale=1) #so this is not a mask, this is a score map (more values than 0 and 255)
    cv.imshow('BackProj', backproj) 

    maskF = cv.inRange(backproj, np.array((0.,60.,32.)), np.array((179.,255.,255.)))

    backproj = cv.bitwise_and(backproj, maskF)
    _, tracked_window = cv.meanShift()
                       