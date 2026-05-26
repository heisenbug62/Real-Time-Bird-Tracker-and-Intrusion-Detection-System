import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Restricted zone line position
LINE_Y = 300

while True:
    success, frame = cap.read()

    if not success:
        break

    # Run detection + tracking
    results = model.track(frame, persist=True)

    result = results[0]

    # Draw restricted zone line
    cv2.line(
        frame,
        (0, LINE_Y),
        (frame.shape[1], LINE_Y),
        (0, 0, 255),
        3
    )

    # Loop through detections
    for box in result.boxes:

        # Get class ID
        cls_id = int(box.cls[0])

        # Confidence score
        confidence = float(box.conf[0])

        # Convert class ID to class name
        class_name = model.names[cls_id]

        # Only process birds
        if class_name == "bird":

            # Get tracking ID
            track_id = int(box.id[0]) if box.id is not None else -1

            # Bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Calculate center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Draw rectangle around bird
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw center point
            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (255, 0, 0),
                -1
            )

            # Create label
            label = f"ID {track_id} | bird {confidence:.2f}"

            # Draw label
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Intrusion detection
            if center_y > LINE_Y:

                cv2.putText(
                    frame,
                    "INTRUSION DETECTED",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

    # Show output
    cv2.imshow("Bird Intrusion Detection System", frame)

    # Exit on q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()