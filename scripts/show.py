import numpy as np
import cv2 as cv

image = cv.imread("../Images/image1.JPEG")
cv.namedWindow("Image", cv.WINDOW_NORMAL)
cv.imshow("Image", image)
cv.waitKey(0)