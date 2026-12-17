
import tensorflow as tf
import tensorflow_hub as hub
import cv2

model = hub.load("https://tfhub.dev/google/openimages_v4/ssd_mobilenet_v2/1")

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    image = tf.convert_to_tensor(frame[:, :, ::-1][None, ...], dtype=tf.uint8)
    result = model(image)

    h, w = frame.shape[:2]

    for box, score in zip(result["detection_boxes"][0], result["detection_scores"][0]):
        if score > 0.3:
            y1, x1, y2, x2 = box.numpy()
            cv2.rectangle(frame, (int(x1*w), int(y1*h)),
                          (int(x2*w), int(y2*h)), (0,255,0), 2)

    cv2.imshow("Real-Time Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
