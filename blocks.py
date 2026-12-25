"""Find the ball and the two tapes in the frames of one video."""
import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt

# Fit a straight line to timestamp versus inferred frame number,
# assuming a constant frame rate and small timestamp-rounding errors.
def read_times(folder):
    """Return the time (s) of every frame, without the phone's rounding."""
    times = np.loadtxt(folder / "times.csv", delimiter=",", skiprows=1, usecols=1)
    # The frames are evenly spaced, so put the times on a straight line.
    number = np.round((times - times[0]) / np.median(np.diff(times)))
    return np.polyval(np.polyfit(number, times, 1), number)


def find_background(files):
    images = [cv.imread(str(f)) for f in files]
    background = np.median(images, axis=0)
    return background.astype(np.uint8)


def find_ball(files, background):
    """Return the fall: one row [frame number, x, y] per frame, in pixels."""
    background = cv.GaussianBlur(background, (5, 5), 0)     #smooths small image variations
    rows, columns = background.shape[:2]    #- gives the image’s height and width.
    found = []                  #store ball positions

    for number, file in enumerate(files):
        # 1. Subtract the background. What is left has moved.
        image = cv.GaussianBlur(cv.imread(str(file)), (5, 5), 0)
        difference = cv.absdiff(image, background).max(axis=2)
        mask = (difference > 18).astype(np.uint8)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)) #This performs closing, fills small holes and connects nearby parts of the detected object.

        # 2. Group the pixels into objects. The first one is the background.
        _, _, stats, centres = cv.connectedComponentsWithStats(mask)
        x, y, width, height, area = stats[1:].T

        # 3. The ball is the largest object that does not touch the edge of the
        inside = (x > 2) & (y > 2) & (x + width < columns - 2) & (y + height < rows - 2)
        area = area * inside
        if area.max(initial=0) > 100:
            found.append([number, *centres[1 + area.argmax()]])

    # Input frames were explicitly selected from the downward mid-flight segment.
    return np.array(found)


def find_tapes(background):
    """Return the height (y, in pixels) of the upper and the lower black tape."""
    gray = cv.GaussianBlur(cv.cvtColor(background, cv.COLOR_BGR2GRAY), (5, 5), 0)
    # 1. A black-hat filter keeps dark things that are thin from top to bottom.
    kernel = np.ones((int(0.08 * len(gray)) | 1, 1), np.uint8)
    thin = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel)
    # 2. The tapes are the two largest strips that are wider than they are high.
    _, _, stats, centres = cv.connectedComponentsWithStats((thin > 60).astype(np.uint8))
    stats, centres = stats[1:], centres[1:]
    wide = stats[:, cv.CC_STAT_WIDTH] > 1.8 * stats[:, cv.CC_STAT_HEIGHT]
    largest = np.argsort(stats[:, cv.CC_STAT_AREA] * wide)[-2:]
    return np.sort(centres[largest, 1])


def show(file, ball, used, tapes, title):
    """Draw the detected positions on one photo."""
    plt.figure(figsize=(4, 6))
    plt.imshow(cv.cvtColor(cv.imread(str(file)), cv.COLOR_BGR2RGB))
    plt.plot(ball[~used, 1], ball[~used, 2], "+", color="gray", label="Not used")
    plt.plot(ball[used, 1], ball[used, 2], "r+", label="Used")
    plt.hlines(tapes, 0, plt.xlim()[1], color="magenta", label="Tapes")
    plt.title(title)
    plt.legend()
    plt.axis("off")
    plt.show()
