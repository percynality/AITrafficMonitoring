import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile

st.title("AI Traffic Monitoring System")

st.write("Upload a traffic video to analyze vehicle flow and traffic density.")

uploaded_video = st.file_uploader("Upload Traffic Video", type=["mp4","mov","avi"])

if uploaded_video:

    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())

    st.video(uploaded_video)

    if st.button("Start Analysis"):

        model = YOLO("yolov8n.pt")

        cap = cv2.VideoCapture(tfile.name)

        line_position = 200

        counted_ids = set()

        car_count = 0
        bike_count = 0
        bus_count = 0
        truck_count = 0

        frame_window = st.image([])

        frame_count = 0

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            # Skip frames for speed
            if frame_count % 3 != 0:
                continue

            # Resize frame for faster CPU processing
            frame = cv2.resize(frame, (640,360))

            results = model.track(frame, persist=True, conf=0.6, verbose=False)[0]

            if results.boxes is None:
                frame_window.image(frame, channels="BGR")
                continue

            boxes = results.boxes.xyxy.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy()

            # Safe ID handling (fix for your error)
            if results.boxes.id is not None:
                ids = results.boxes.id.cpu().numpy()
            else:
                ids = [None] * len(boxes)

            for box, cls, track_id in zip(boxes, classes, ids):

                if track_id is None:
                    continue

                cls = int(cls)
                track_id = int(track_id)

                if cls in [2,3,5,7]:

                    x1,y1,x2,y2 = map(int, box)

                    cx = int((x1+x2)/2)
                    cy = int((y1+y2)/2)

                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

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

            cv2.line(frame,(0,line_position),(640,line_position),(0,255,0),3)

            total = car_count + bike_count + bus_count + truck_count

            if total < 5:
                traffic_level = "LOW"
            elif total < 15:
                traffic_level = "MEDIUM"
            else:
                traffic_level = "HEAVY"

            cv2.putText(frame,f"Cars: {car_count}",(20,40),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

            cv2.putText(frame,f"Bikes: {bike_count}",(20,70),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

            cv2.putText(frame,f"Buses: {bus_count}",(20,100),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

            cv2.putText(frame,f"Trucks: {truck_count}",(20,130),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

            cv2.putText(frame,f"Traffic: {traffic_level}",(20,180),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),3)

            frame_window.image(frame, channels="BGR")

        cap.release()
