from flask import Flask, render_template
from proctor import face_detection

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/start')
def start_exam():
    # Start webcam face detection
    face_detection.start_camera()
    return "<h1>Exam started! Face detection is running...</h1>"

if __name__ == '__main__':
    app.run(debug=True)
