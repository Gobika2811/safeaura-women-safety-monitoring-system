import os
import time
import threading
import smtplib
import requests
from email.message import EmailMessage
from queue import Queue, Empty
from datetime import datetime
import logging
import cv2
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import torch
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

# =========================
# ==== Configuration ======
# =========================

SENDER_EMAIL = os.getenv("SENDER_EMAIL", "tharundev4@gmail.com")
SENDER_PASS = os.getenv("SENDER_PASS", "zknb ykov mhnc uyol")
ALERT_EMAIL = os.getenv("ALERT_EMAIL", "kit28.24bam060@gmail.com")
SMS_PHONE = os.getenv("SMS_PHONE", "")
TEXTBELT_API_KEY = os.getenv("TEXTBELT_API_KEY", "textbelt")

GENDER_WORKERS = 2
GENDER_PROCESS_EVERY_N = 10
GENDER_CONF_THRESHOLD = 0.60
ALERT_COOLDOWN_SECONDS = 30
MAX_LOST = 10  # frames to keep lost objects

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('surveillance.log'),
        logging.StreamHandler()
    ]
)

class EnhancedSurveillanceSystem:
    def __init__(self, camera_index=0, model_path=None):
        self.camera_index = camera_index
        self.running = True
        self.frame_count = 0
        self.last_alert_time = 0

        # Centroid tracking
        self.person_tracker = {}
        self.next_person_id = 1

        # Gender detection
        self.gender_executor = ThreadPoolExecutor(max_workers=GENDER_WORKERS)
        self.gender_futures = {}
        self.gender_results = {}
        self.next_task_id = 1
        self._task_lock = threading.Lock()

        # Alert thread
        self.alert_queue = Queue()
        self._alert_thread_stop = threading.Event()
        self.alert_thread = threading.Thread(target=self._process_alerts, daemon=True)
        self.alert_thread.start()

        # Initialize components
        self._init_camera()
        self._init_yolo()
        self._load_models(model_path)
        self.scaler = StandardScaler()

        logging.info("Enhanced Surveillance System initialized")

    # -----------------------
    # Initialization
    # -----------------------
    def _init_camera(self):
        try:
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        except Exception:
            self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError("Failed to open camera")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        logging.info("Camera initialized (WxH: 640x480)")

    def _init_yolo(self):
        try:
            self.yolo_model = YOLO("yolov8n.pt")
            logging.info("YOLOv8 model loaded")
        except Exception as e:
            logging.error(f"Failed to load YOLO model: {e}")
            self.yolo_model = None

    def _load_models(self, model_path):
        try:
            if model_path and os.path.exists(model_path):
                self.fight_model = load_model(model_path)
                logging.info("Violence detection model loaded")
            else:
                self.fight_model = None
                logging.warning("Violence model not found, skipping")
        except Exception as e:
            logging.error(f"Error loading model: {e}")
            self.fight_model = None

    # -----------------------
    # Alert functions
    # -----------------------
    def _process_alerts(self):
        while not self._alert_thread_stop.is_set():
            try:
                alert_type, alert_message = self.alert_queue.get(timeout=1)
                logging.warning(f"ALERT [{alert_type.upper()}]: {alert_message}")
                try:
                    threading.Thread(target=self._send_email_alert, args=(alert_type, alert_message), daemon=True).start()
                    threading.Thread(target=self._send_sms_alert, args=(alert_message,), daemon=True).start()
                except Exception as e:
                    logging.error(f"Failed to start alert threads: {e}")
                self.alert_queue.task_done()
            except Empty:
                continue
            except Exception as e:
                logging.error(f"Error processing alert: {e}")

    def _send_email_alert(self, alert_type, alert_message):
        try:
            msg = EmailMessage()
            msg["Subject"] = f"Surveillance Alert: {alert_type.upper()}"
            msg["From"] = SENDER_EMAIL
            msg["To"] = ALERT_EMAIL
            msg.set_content(f"Alert detected at {datetime.now()}:\n\n{alert_message}")
            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                server.login(SENDER_EMAIL, SENDER_PASS)
                server.send_message(msg)
            logging.info("Email alert sent")
        except Exception as e:
            logging.error(f"Failed to send email alert: {e}")

    def _send_sms_alert(self, message):
        if not SMS_PHONE:
            return
        try:
            resp = requests.post(
                "https://textbelt.com/text",
                {"phone": SMS_PHONE, "message": f"[Surveillance Alert] {message}", "key": TEXTBELT_API_KEY},
                timeout=10
            )
            result = resp.json()
            if result.get("success"):
                logging.info("SMS alert sent")
            else:
                logging.warning(f"SMS failed: {result}")
        except Exception as e:
            logging.error(f"Failed to send SMS alert: {e}")

    def _trigger_alert(self, alert_type, message):
        now = time.time()
        if now - self.last_alert_time < ALERT_COOLDOWN_SECONDS:
            return
        self.last_alert_time = now
        self.alert_queue.put((alert_type, message))

    # -----------------------
    # Gender detection
    # -----------------------
    def _submit_gender_task(self, face_img, bbox):
        if face_img is None or face_img.size == 0:
            return None
        with self._task_lock:
            task_id = self.next_task_id
            self.next_task_id += 1
        meta = {'bbox': bbox, 'timestamp': time.time(), 'task_id': task_id}
        future = self.gender_executor.submit(self._detect_gender_worker, face_img.copy(), meta)
        self.gender_futures[future] = meta
        return task_id

    def _detect_gender_worker(self, face_img, meta):
        try:
            h, w = face_img.shape[:2]
            if max(w,h) > 320:
                scale = 320/max(w,h)
                face_img = cv2.resize(face_img, (int(w*scale), int(h*scale)))
            rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            results = DeepFace.analyze(rgb_face, actions=['gender'], detector_backend='ssd', enforce_detection=False, silent=True)
            res = results[0] if isinstance(results, list) else results
            gender = res.get('dominant_gender','Unknown')
            gender_conf = 0.0
            gender_dict = res.get('gender',{})
            if isinstance(gender_dict, dict) and gender in gender_dict:
                try:
                    gender_conf = float(gender_dict[gender])/100.0
                except:
                    gender_conf = float(gender_dict[gender])
            return {'task_id': meta['task_id'],'gender': gender,'confidence': gender_conf,'bbox': meta['bbox'],'timestamp': time.time()}
        except Exception as e:
            logging.error(f"Gender worker error: {e}")
            return {'task_id': meta['task_id'],'gender':'Unknown','confidence':0.0,'bbox': meta['bbox'],'timestamp': time.time()}

    def _collect_finished_gender_tasks(self):
        completed = []
        for future, meta in list(self.gender_futures.items()):
            if future.done():
                try:
                    res = future.result(timeout=0)
                    tid = res.get('task_id')
                    self.gender_results[tid] = res
                except Exception as e:
                    logging.error(f"Error retrieving gender future result: {e}")
                completed.append(future)
        for fut in completed:
            self.gender_futures.pop(fut, None)

    # -----------------------
    # Tracking
    # -----------------------
    def update_trackers(self, detections):
        new_centroids = []
        for (x1, y1, x2, y2, conf) in detections:
            cx = int((x1+x2)/2)
            cy = int((y1+y2)/2)
            new_centroids.append(((x1,y1,x2,y2), (cx,cy)))

        used_ids = set()
        for bbox, centroid in new_centroids:
            matched_id = None
            for pid, pdata in self.person_tracker.items():
                if pid in used_ids:
                    continue
                old_cx, old_cy = pdata['centroid']
                dist = np.sqrt((centroid[0]-old_cx)**2 + (centroid[1]-old_cy)**2)
                if dist < 50:
                    matched_id = pid
                    break
            if matched_id:
                self.person_tracker[matched_id]['bbox'] = bbox
                self.person_tracker[matched_id]['centroid'] = centroid
                self.person_tracker[matched_id]['lost'] = 0
                used_ids.add(matched_id)
            else:
                self.person_tracker[self.next_person_id] = {'bbox':bbox,'centroid':centroid,'lost':0}
                self.next_person_id += 1

        for pid in list(self.person_tracker.keys()):
            if pid not in used_ids:
                self.person_tracker[pid]['lost'] += 1
                if self.person_tracker[pid]['lost'] > MAX_LOST:
                    del self.person_tracker[pid]

    # -----------------------
    # Main loop
    # -----------------------
    def run(self):
        logging.info("Surveillance system started")
        prev_time = time.time()
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    logging.error("Failed to read frame")
                    break
                self.frame_count += 1

                try:
                    frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=25)
                except:
                    pass

                # YOLO detection
                person_boxes = []
                if self.yolo_model:
                    try:
                        small_frame = cv2.resize(frame, (640,480))
                        results = self.yolo_model(small_frame)
                        for r in results:
                            boxes = r.boxes
                            if boxes is None:
                                continue
                            for b in boxes:
                                cls = int(b.cls[0]) if hasattr(b.cls,"__getitem__") else int(b.cls)
                                conf = float(b.conf[0]) if hasattr(b.conf,"__getitem__") else float(b.conf)
                                name = self.yolo_model.names[cls] if hasattr(self.yolo_model,'names') else str(cls)
                                if name.lower()=='person' and conf>0.45:
                                    xy = b.xyxy[0].cpu().numpy() if torch.is_tensor(b.xyxy[0]) else b.xyxy[0]
                                    x1,y1,x2,y2 = map(int,xy)
                                    person_boxes.append((x1,y1,x2,y2,conf))
                    except Exception as e:
                        logging.debug(f"YOLO error: {e}")

                # Update trackers
                self.update_trackers(person_boxes)

                # Gender detection
                if person_boxes and (self.frame_count % GENDER_PROCESS_EVERY_N)==0:
                    for (x1,y1,x2,y2,conf) in person_boxes:
                        ph=y2-y1
                        pw=x2-x1
                        face_y1=y1
                        face_y2=y1+max(int(ph*0.45),30)
                        face_x1=x1+int(pw*0.05)
                        face_x2=x2-int(pw*0.05)
                        face_crop = frame[face_y1:face_y2, face_x1:face_x2]
                        task_id = self._submit_gender_task(face_crop,(face_x1,face_y1,face_x2,face_y2))
                        if task_id:
                            self.gender_results[task_id] = {'task_id':task_id,'gender':'Analyzing','confidence':0.0,'bbox':(face_x1,face_y1,face_x2,face_y2),'timestamp':time.time()}

                self._collect_finished_gender_tasks()

                # Draw tracked boxes
                for pid, pdata in self.person_tracker.items():
                    x1,y1,x2,y2 = pdata['bbox']
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                    cv2.putText(frame,f"ID {pid}",(x1,max(y1-8,0)),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

                # Draw gender overlay
                now_ts = time.time()
                for tid,res in list(self.gender_results.items()):
                    rx1,ry1,rx2,ry2 = res['bbox']
                    for pid,pdata in self.person_tracker.items():
                        x1,y1,x2,y2 = pdata['bbox']
                        if rx1<x2 and rx2>x1 and ry1<y2 and ry2>y1:
                            label = res['gender']
                            conf = res['confidence']
                            color=(255,0,0) if label.lower().startswith('man') else (255,0,255) if label.lower().startswith('woman') else (0,255,255)
                            disp = f"{label} ({conf:.2f})" if label!='Analyzing' else "Analyzing..."
                            cv2.putText(frame, disp, (x1,max(y1-25,0)),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
                            if label not in ('Analyzing','Unknown') and conf>=GENDER_CONF_THRESHOLD:
                                self._trigger_alert("PERSON_DETECTED",f"{label} detected with confidence {conf:.2f} at {datetime.now()}")
                    if now_ts - res['timestamp']>8.0:
                        self.gender_results.pop(tid,None)

                # Show FPS
                now2 = time.time()
                fps = 1.0/(now2-prev_time) if (now2-prev_time)>0 else 0.0
                prev_time=now2
                cv2.putText(frame,f"FPS: {fps:.1f}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

                cv2.imshow("Surveillance", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.stop()
                    break

        except Exception as e:
            logging.error(f"Error in main loop: {e}")
        finally:
            self.stop()

    def stop(self):
        self.running = False
        try:
            self._alert_thread_stop.set()
            self.gender_executor.shutdown(wait=False)
            if hasattr(self,'cap'):
                self.cap.release()
            cv2.destroyAllWindows()
            logging.info("Surveillance system stopped")
        except Exception as e:
            logging.error(f"Error during stop: {e}")

if __name__=="__main__":
    model_path = r"C:\Users\Admin\OneDrive\Documents\safeaura\rwf_model.h5"
    try:
        surveillance = EnhancedSurveillanceSystem(camera_index=0, model_path=model_path)
        surveillance.run()
    except Exception as e:
        logging.error(f"Failed to start surveillance system: {e}")
        print(f"Error: {e}")

