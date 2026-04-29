import cv2

# Load first frame of your video
cap = cv2.VideoCapture("test_video.mp4")
ret, frame = cap.read()
cap.release()

# Let you draw ROI with mouse
roi = cv2.selectROI("Draw ROI — press ENTER when done, C to cancel", frame)
cv2.destroyAllWindows()

h, w = frame.shape[:2]
x1 = roi[0]
y1 = roi[1]
x2 = roi[0] + roi[2]
y2 = roi[1] + roi[3]

print("\n--- Copy these values into intrusion_detector.py ---")
print(f'"roi": {{')
print(f'    "x1": {x1/w:.2f},')
print(f'    "y1": {y1/h:.2f},')
print(f'    "x2": {x2/w:.2f},')
print(f'    "y2": {y2/h:.2f},')
print(f'}}')