import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open video
cap = cv2.VideoCapture("videos/traffic.mp4")

# Counting line
line_position = 400

# Track counted vehicles
counted_ids = set()

# Counters
car_count = 0
bike_count = 0
bus_count = 0
truck_count = 0

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # Detection + tracking with confidence filtering
    results = model.track(frame, persist=True, conf=0.7)[0]

    if results.boxes is None:
        continue

    boxes = results.boxes.xyxy.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy()
    ids = results.boxes.id.cpu().numpy()

    for box, cls, track_id in zip(boxes, classes, ids):

        cls = int(cls)
        track_id = int(track_id)

        # Only vehicle classes
        if cls in [2,3,5,7]:

            x1,y1,x2,y2 = map(int, box)

            # Center of vehicle
            cx = int((x1+x2)/2)
            cy = int((y1+y2)/2)

            # Draw bounding box
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

            # Draw center point
            cv2.circle(frame,(cx,cy),5,(0,0,255),-1)

            # Count vehicle when crossing line
            if cy > line_position and track_id not in counted_ids:

                counted_ids.add(track_id)

                if cls == 2:
                    car_count += 1
                elif cls == 3:
                    bike_count += 1
                elif cls == 5:
                    bus_count += 1
                elif cls == 7:
                    truck_count += 1

    # Draw counting line
    cv2.line(frame,(0,line_position),(1200,line_position),(0,255,0),3)

    # Display vehicle counts
    cv2.putText(frame,f"Cars: {car_count}",(20,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.putText(frame,f"Bikes: {bike_count}",(20,80),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.putText(frame,f"Buses: {bus_count}",(20,120),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.putText(frame,f"Trucks: {truck_count}",(20,160),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    # Total vehicles
    total_vehicles = car_count + bike_count + bus_count + truck_count

    # Traffic density logic
    if total_vehicles < 5:
        traffic_level = "LOW"
    elif total_vehicles < 15:
        traffic_level = "MEDIUM"
    else:
        traffic_level = "HEAVY"

    # Display traffic level
    cv2.putText(frame,f"Traffic Level: {traffic_level}",(20,220),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),3)

    cv2.imshow("Traffic Monitoring System",frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()