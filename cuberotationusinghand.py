from ursina import *
import cv2
from PIL import Image
import mediapipe as mp
import time


from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# -------------------------
# MediaPipe initialization
# -------------------------

base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(
    options
)

# -------------------------
# Ursina initialization
# -------------------------
app = Ursina()

# Open webcam
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Initial webcam texture
ret, frame = cam.read()

if ret:
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    webcam_texture = Texture(Image.fromarray(frame))
else:
    webcam_texture = None

# Webcam background
webcam_bg = Entity(
    model='quad',
    position=(0, 0, 21),
    scale=(32, 18),
    texture=webcam_texture
)

# 3D object
cube = Entity(
    model='cube',
    color=color.azure,
    scale=2,
    position=(0, 0, 0)
)

faces = [
    Entity(parent=cube,model='quad',color=color.blue,position=(0,0.501,0),rotation_x=90),
    Entity(parent=cube,model='quad',color=color.orange,position=(0,-0.5001,0),rotation_x=-90),
    Entity(parent=cube,model='quad',color=color.red,position=(0,0,-0.5001)),
    Entity(parent=cube,model='quad',color=color.green,position=(0,0,0.5001),rotation_y=180),
    Entity(parent=cube, model='quad', color=color.pink,position=(0.5001, 0, 0), rotation_y=-90),
    Entity(parent=cube, model='quad', color=color.yellow,position=(-0.5001,0,0),rotation_y=90),
    ]


def update():
    global webcam_texture
    left_rotation=0
    right_rotation=0

    ret, frame = cam.read()

    if ret:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        webcam_texture = Texture(Image.fromarray(frame))
        webcam_bg.texture = webcam_texture


    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=frame
    )

    timestamp = time.monotonic_ns() // 1_000_000

    result = detector.detect_for_video(
        mp_image, timestamp
    )

    print("Hands detected:", len(result.hand_landmarks))
    #'''
    if result.hand_landmarks:

        for i, hand in enumerate(result.hand_landmarks):

            hand_name = (
                result.handedness[i][0].category_name
            )

            # Wrist landmark
            wrist = hand[0]

            if hand_name == "Left":

                # Vertical movement controls X
                left_rotation = (
                    0.5 - wrist.z
                ) * 180

            elif hand_name == "Right":

                # Horizontal movement controls Y
                right_rotation = (
                    wrist.x - 0.5
                ) * 360
        #'''
        cube.rotation_z = left_rotation
        cube.rotation_x = right_rotation
    return

'''
def input(key):
    if key == 'escape':
        cam.release()
        application.quit()
'''
app.run()

