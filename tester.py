"""Test hors ligne sur les dernières images de chaque série."""
import sys, zipfile
from tensorflow import keras
from commun import *
from webcam_app import Reader, HandGate
gate = HandGate()

reader = Reader(keras.models.load_model(MODEL,compile=False))
frame = np.full((480,640,3),210,np.uint8)
box, blank = square(frame)
assert box==(300,90,300)
reader.calibrate(blank)
with zipfile.ZipFile(sys.argv[1]) as z:
    for letter in LETTERS:
        files = sorted(n for n in z.namelist() if n.endswith('.png') and Path(n).parent.name==letter)
        assert not reader.read(blank)[1] and not reader.history
        for n in files[-8:]:
            img = cv2.imdecode(np.frombuffer(z.read(n),np.uint8),1)
            frame[90:390,300:600] = cv2.resize(img,(300,300))
            _, _, label, valid = reader.read_frame(frame,gate)
        print(letter, '->', label)

for k in range(30):
    a = np.random.default_rng(k).integers(0,256,(12+k,16+k,3),dtype=np.uint8)
    frame = cv2.resize(a,(640,480))
    reader.history.extend([np.eye(26)[2]]*5)
    _,_,label,valid = reader.read_frame(frame,gate)
    assert not valid and not reader.history and not reader.top and not reader.streak, (k,label)
gate.close()
print('30 fonds sans main rejetés')
