from pathlib import Path
import string
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "perso.keras"
LETTERS = string.ascii_uppercase

def square(frame):
    h,w = frame.shape[:2]
    side = min(300,h,w)
    x,y = max(0,w-side-40),(h-side)//2
    return (x,y,side), cv2.resize(frame[y:y+side,x:x+side],(64,64))

def prepare(bgr):
    # Contraste local et écart rouge-bleu, indépendants de la luminosité globale.
    img = cv2.resize(bgr,(40,40),interpolation=cv2.INTER_AREA).astype('float32')
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    chroma = img[:,:,2]-img[:,:,0]
    def norm(a):
        return np.clip((a-a.mean())/max(float(a.std()),8.),-3,3)
    return np.stack([norm(gray),norm(chroma)],axis=-1)
