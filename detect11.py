# Import necessary modules
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QLabel, QVBoxLayout, QHBoxLayout, QWidget, QTableWidget, QTableWidgetItem
from PyQt5.QtGui import QImage, QPixmap, QIcon, QPalette, QColor, QFont
from PyQt5.QtCore import Qt, QTimer
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import mysql.connector

def faceBox(faceNet, frame):
    frameHeight = frame.shape[0]
    frameWidth = frame.shape[1]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], swapRB=False)
    faceNet.setInput(blob)
    detection = faceNet.forward()
    bboxs = []
    for i in range(detection.shape[2]):
        confidence = detection[0, 0, i, 2]
        if confidence > 0.7:
            x1 = int(detection[0, 0, i, 3] * frameWidth)
            y1 = int(detection[0, 0, i, 4] * frameHeight)
            x2 = int(detection[0, 0, i, 5] * frameWidth)
            y2 = int(detection[0, 0, i, 6] * frameHeight)
            bboxs.append([x1, y1, x2, y2])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return frame, bboxs

class AcneDetector(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        self.setWindowTitle('Acne Detector')
        self.setGeometry(100, 100, 1100, 600)

        # Set background color
        palette = QPalette()
        palette.setColor(QPalette.Background, QColor(255, 192, 203))  # Pink color
        self.setPalette(palette)

        # Set window icon
        self.setWindowIcon(QIcon('icon.png'))

        # Create layout
        main_layout = QVBoxLayout()
        video_layout = QHBoxLayout()
        result_layout = QVBoxLayout()

        # Add description label
        description_label = QLabel("Aplikasi yang akan menampilkan urutan pemakaian dan rekomendasi Skincare rutin sesuai dengan masalah kulit wajah.", self)
        description_label.setWordWrap(True)
        description_label.setFont(QFont("Arial", 14, QFont.Bold))
        description_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(description_label)

        self.video_label = QLabel(self)
        video_layout.addWidget(self.video_label)

        self.captured_image_label = QLabel(self)
        result_layout.addWidget(self.captured_image_label)

        self.capture_button = QPushButton('Capture', self)
        result_layout.addWidget(self.capture_button)
        self.capture_button.clicked.connect(self.capture_image)

        self.table_widget = QTableWidget()
        self.table_widget.setRowCount(6)  # Set initial rows
        self.table_widget.setColumnCount(5)
        self.table_widget.setHorizontalHeaderLabels(["Acne Type", "Product Name", "Description", "Age", "Gender"])
        result_layout.addWidget(self.table_widget)

        # Set layouts
        video_layout.addLayout(result_layout)
        main_layout.addLayout(video_layout)
        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        self.show()

        self.cap = cv2.VideoCapture(0)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.display_video_stream)
        self.timer.start(30)

        self.model = load_model('acne_model.h5')
        self.acne_types = ['Normal', 'Blackheads', 'Crysts', 'Papules', 'Pustules', 'Whiteheads']

        # Load face, age, and gender models
        faceProto = "opencv_face_detector.pbtxt"
        faceModel = "opencv_face_detector_uint8.pb"
        ageProto = "age_deploy.prototxt"
        ageModel = "age_net.caffemodel"
        genderProto = "gender_deploy.prototxt"
        genderModel = "gender_net.caffemodel"

        self.faceNet = cv2.dnn.readNet(faceModel, faceProto)
        self.ageNet = cv2.dnn.readNet(ageModel, ageProto)
        self.genderNet = cv2.dnn.readNet(genderModel, genderProto)

        self.MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
        self.ageList = ['0-2', '4-6', '8-12', '13-18', '19-29', '30-39', '40-59', '60-100']
        self.genderList = ['Pria', 'Wanita']

        # MySQL connection
        self.db = mysql.connector.connect(
            host="localhost",
            user="root",
            password="",
            database="skincare_db"
        )

    def display_video_stream(self):
        _, frame = self.cap.read()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize the frame to reduce its width (e.g., to 640 pixels wide)
        width = 640  # Adjust this width as needed
        height = int(frame.shape[0] * (width / frame.shape[1]))
        frame = cv2.resize(frame, (width, height))

        frame, bboxs = faceBox(self.faceNet, frame)

        if bboxs:
            for bbox in bboxs:
                face = frame[max(0, bbox[1] - 20):min(bbox[3] + 20, frame.shape[0] - 1), max(0, bbox[0] - 20):min(bbox[2] + 20, frame.shape[1] - 1)]
                if face.size != 0:
                    blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), self.MODEL_MEAN_VALUES, swapRB=False)

                    self.genderNet.setInput(blob)
                    genderPred = self.genderNet.forward()
                    gender = self.genderList[genderPred[0].argmax()]

                    self.ageNet.setInput(blob)
                    agePred = self.ageNet.forward()
                    age = self.ageList[agePred[0].argmax()]

                    label = "{},{}".format(gender, age)
                    cv2.rectangle(frame, (bbox[0], bbox[1] - 30), (bbox[2], bbox[1]), (0, 255, 0), -1)
                    cv2.putText(frame, label, (bbox[0], bbox[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        image = QImage(frame, frame.shape[1], frame.shape[0], QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(image))

    def capture_image(self):
        _, frame = self.cap.read()
        # Save the image
        cv2.imwrite('captured_image.jpg', frame)
        
        # Resize the captured frame (e.g., to 320 pixels wide)
        width = 320  # Adjust this width as needed
        height = int(frame.shape[0] * (width / frame.shape[1]))
        frame = cv2.resize(frame, (width, height))
        
        # Convert the frame to RGB for display
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = QImage(frame, frame.shape[1], frame.shape[0], QImage.Format_RGB888)
        
        # Display the resized captured image
        self.captured_image_label.setPixmap(QPixmap.fromImage(image))
        # Predict the type of acne
        self.detect_acne(frame)

    def detect_acne(self, frame):
        # Preprocess the image for acne detection
        img = cv2.resize(frame, (224, 224))
        img = np.expand_dims(img, axis=0)
        img = img / 255.0

        predictions = self.model.predict(img)
        acne_type_index = np.argmax(predictions)
        acne_type = self.acne_types[acne_type_index]

        # Fetch skincare data from database
        cursor = self.db.cursor()
        cursor.execute(f"SELECT product_name, description FROM skincare WHERE acne_type='{acne_type}'")
        result = cursor.fetchall()

        # Perform age and gender detection
        frame, bboxs = faceBox(self.faceNet, frame)
        age = "N/A"
        gender = "N/A"
        if bboxs:
            bbox = bboxs[0]
            face = frame[max(0, bbox[1] - 20):min(bbox[3] + 20, frame.shape[0] - 1), max(0, bbox[0] - 20):min(bbox[2] + 20, frame.shape[1] - 1)]
            if face.size != 0:
                blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), self.MODEL_MEAN_VALUES, swapRB=False)

                self.genderNet.setInput(blob)
                genderPred = self.genderNet.forward()
                gender = self.genderList[genderPred[0].argmax()]

                self.ageNet.setInput(blob)
                agePred = self.ageNet.forward()
                age = self.ageList[agePred[0].argmax()]

        # Update table with results
        self.table_widget.setRowCount(len(result) + 1)
        self.table_widget.setColumnCount(5)
        self.table_widget.setHorizontalHeaderLabels(["Acne Type", "Product Name", "Description", "Age", "Gender"])

        # Set acne type, age, and gender in the table
        for row_number, row_data in enumerate(result):
            self.table_widget.setItem(row_number, 0, QTableWidgetItem(acne_type))
            self.table_widget.setItem(row_number, 1, QTableWidgetItem(row_data[0]))
            self.table_widget.setItem(row_number, 2, QTableWidgetItem(row_data[1]))
            self.table_widget.setItem(row_number, 3, QTableWidgetItem(age))
            self.table_widget.setItem(row_number, 4, QTableWidgetItem(gender))

        # Add the last row with acne type, age, and gender
        self.table_widget.setItem(len(result), 0, QTableWidgetItem(acne_type))
        self.table_widget.setItem(len(result), 3, QTableWidgetItem(age))
        self.table_widget.setItem(len(result), 4, QTableWidgetItem(gender))

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = AcneDetector()
    sys.exit(app.exec_())
