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
'''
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
plt.suptitle("Using histograms", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()
'''

criteriaF = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 1,20) #for the two numbers: maxCount, Epsilon

hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
backproj = cv.calcBackProject([hsv], [0], roi_hist, [0,180], scale=1) 
_,binary = cv.threshold(backproj,150,255,cv.THRESH_BINARY)
contours,_ = cv.findContours(binary,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
largest_contour = max(contours, key=cv.contourArea)

'''
largest_index, largest_contour = max(
    enumerate(contours),  #gives index and the result of it
    key=lambda item: cv.contourArea(item[1])
)

print(largest_index , "<--  here")
idx, cont = enumerate(contours)

largest_index, largest_contour = max(
    (idx, cont),  #gives index and the result of it
    key=cv.contourArea(cont)
)
'''

bbox = cv.boundingRect(contours[6])

#bbox = (101, 736, 46, 106)
tracked_window = bbox
x,y,w,h  = bbox

draw_color = [51, 153, 255]
points = [] # [x, y, color_id]

print(bbox)

while(True):
    ret, frame = cap.read()
    if ret is False:
        break

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    backproj = cv.calcBackProject([hsv], [0], roi_hist, [0,180], scale=1) #so this is not a mask, this is a score map (more values than 0 and 255)
    

    maskF = cv.inRange(hsv, np.array((0.,60.,32.)), np.array((179.,255.,255.)))

    backproj = cv.bitwise_and(backproj, maskF)
    cv.imshow('BackProj', backproj) 
    _, tracked_window = cv.meanShift(backproj,tracked_window,criteria=criteriaF)
    x, y, w, h = tracked_window
    #cv.rectangle(frame, (x,y), (x+w, y+h),(255, 0, 0),2)
    cv.circle(frame,(x+(w//2),y), 1, (0,0,255), 4)

    cv.imshow("MINE",frame)

    if cv.waitKey(30) & 0xFF == 27:
        break