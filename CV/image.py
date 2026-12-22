import os 
import cv2 
import numpy as np
import matplotlib as plt

image_path = os.path.join('.', 'media', 'fat_gumball.jpg')

print(image_path)

# read image
img = cv2.imread(image_path)

print(img.shape)

# crop image
img_out = img[220:950, 800:1600]

#convert colorspace 
img_out = cv2.cvtColor(img_out, cv2.COLOR_BGR2HSV)

# write image
cv2.imwrite(os.path.join('.', 'media', 'fat_gumball_out.jpg'), img_out)

# show image


# create a 9x9 grid around each pixel to average them and create blur
k_size = 90
img_blur = cv2.blur(img_out, (k_size, k_size))

# capture the blue chanel
img_blue = img[:, :, 1]

# absolute threshold
ret, img_thresh = cv2.threshold(img_blue, 80, 255, cv2.THRESH_BINARY)

#with border
img_border = cv2.copyMakeBorder(img,100,100,10,10,cv2.BORDER_REFLECT, value = (255, 0, 0))

#add images -> img_add = a * img1 + b * img2 + y
img_add = cv2.addWeighted(img, 0.3, img_thresh, 0.7, 0)

img_edge = cv2.Canny(img, 100, 200)
img_edge2 = cv2.Canny(img, 50, 60)

cv2.imwrite(os.path.join('.', 'media', 'fat_gumball_blur.jpg'), img_blur)
#cv2.imshow('window', img_out)
#cv2.imshow('window2', img_blur)
#cv2.imshow('window3', img_blue)
#cv2.imshow('window4', img_border)
#cv2.imshow('window6', img_thresh)
#cv2.imshow('window5', img_add)
#cv2.imshow('window7', img_edge)
#cv2.imshow('window8', img_edge2)

# -----------------------------object detection using contours--------------------------------

img_birds = cv2.imread(os.path.join( '.', 'media', 'birds.jpg'))

img_birds_gray = cv2.cvtColor(img_birds, cv2.COLOR_BGR2GRAY)

ret, img_birds_thresh = cv2.threshold(img_birds_gray, 30, 255, cv2.THRESH_BINARY_INV)

contours, hierarchy = cv2.findContours(img_birds_thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

cv2.drawContours(img_birds, contours, -1, (0, 255, 0), 3)

for contour in contours:
    x, y, width, height = cv2.boundingRect(contour)
    cv2.rectangle(img_birds, (x, y), (x + width, y + height), (0, 255, 0), 2)
cv2.imshow('birds', img_birds)
cv2.imshow('birds gray', img_birds_gray)
cv2.imshow('birds thresh', img_birds_thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()