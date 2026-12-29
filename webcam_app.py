"""Reconnaissance A-Z dans le même carré que collecte.py."""
import argparse, time
from poses import PoseMatcher, describe
from collections import deque
from commun import LETTERS, MODEL, prepare, square, cv2, np

class HandGate:
    """Vérifier la présence et la position de la main avant le CNN."""
    def __init__(self,detection=.55,presence=.60):
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        self.mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=(MODEL.parent/'hand_landmarker.task').read_bytes()),
            running_mode=vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=detection, min_hand_presence_confidence=presence)
        self.detector = vision.HandLandmarker.create_from_options(options)

    def check(self, frame, box):
        x,y,side = box
        h,w = frame.shape[:2]
        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=rgb)
        hands = self.detector.detect(image).hand_landmarks
        if not hands:
            # Retry on the unmodified capture square at a larger relative scale.
            crop = np.ascontiguousarray(rgb[y:y+side,x:x+side])
            local = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=crop)
            hands = self.detector.detect(local).hand_landmarks
            x,y,w,h = 0,0,side,side
        if not hands:
            return 'No hand'
        for points in hands:
            xy = np.array([(pt.x*w-x,pt.y*h-y) for pt in points])/side
            inside = np.all((xy>=0)&(xy<=1),axis=1)
            if inside.sum()>=17 and inside[9] and np.ptp(xy,axis=0).max()>=.35:
                self.feature = describe(np.array([(pt.x*w,pt.y*h,pt.z*w) for pt in points]))
                return None
        return 'Recenter'

    def close(self):
        self.detector.close()


class Reader:
    def __init__(self, model, threshold=.75, smoothing=5, confirm=4):
        self.model = model
        self.threshold = threshold
        self.history = deque(maxlen=smoothing)
        self.background = None
        self.matcher = PoseMatcher()

        self.raw = deque(maxlen=smoothing)
        self.confirm = confirm
        self.reset()

    def reset(self):
        self.history.clear()
        self.raw.clear()
        self.matcher.recent.clear()
        self.top = ''
        self.candidate = None
        self.streak = 0

    def calibrate(self, roi):
        self.background = roi.copy()
        self.reset()

    def read_frame(self, frame, gate):
        box,roi = square(frame)
        reason = gate.check(frame,box)
        if reason:
            self.reset()
            return box,roi,reason,False
        return box,roi,*self.read(roi,gate.feature)

    def read(self, roi, feature=None):
        gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        empty = gray.std()<7
        if self.background is not None:
            delta = roi.astype('float32') - self.background
            delta -= np.median(delta,axis=(0,1))
            empty |= (np.abs(delta).mean(axis=2)>22).mean()<.065
        if empty:
            self.reset()
            return 'Empty', False
        p = self.model(prepare(roi)[None], training=False).numpy()[0]
        # Keep CNN scores separate from geometry corrections.
        self.raw.append(p.copy())
        scores = np.mean(self.raw,axis=0)
        self.top = 'CNN   ' + '   |   '.join(f'{LETTERS[i]} {scores[i]:.1%}' for i in scores.argsort()[-3:][::-1])
        if feature is not None:
            p = self.matcher.adjust(p, feature)
        choice = int(p.argmax()) if p.max()>=.5 else None
        self.streak = (self.streak+1 if self.candidate==choice else 1) if choice is not None else 0
        self.candidate = choice
        self.history.append(p)
        if len(self.history)<self.history.maxlen:
            return 'Reading...', False
        avg = np.mean(self.history,axis=0)
        k = int(avg.argmax())
        if avg[k]<self.threshold or p.argmax()!=k or p[k]<.5:
            return 'Uncertain', False
        if self.streak < self.confirm:
            return 'Reading...', False
        return LETTERS[k], True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--threshold',type=float,default=.75)
    parser.add_argument('--smoothing',type=int,default=5)
    parser.add_argument('--confirm',type=int,default=4)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or min(args.smoothing,args.confirm) < 1:
        parser.error('Seuil entre 0 et 1 et lissage positif requis.')
    from tensorflow import keras
    model = keras.models.load_model(MODEL,compile=False)
    if model.output_shape[-1]!=len(LETTERS):
        raise ValueError('Modele incompatible avec A-Z')
    reader = Reader(model,args.threshold,args.smoothing,args.confirm)
    gate = HandGate()
    cap = cv2.VideoCapture(args.camera)
    title = 'ASL | Hand shape + CNN'
    until = 0
    try:
        if not cap.isOpened():
            raise SystemExit('Webcam indisponible. Fermez les autres applications ou essayez --camera 1.')
        while True:
            ok,frame = cap.read()
            if not ok:
                raise SystemExit('Lecture webcam impossible.')
            (x,y,s),roi,label,valid = reader.read_frame(frame,gate)
            color = (110,230,75) if valid else (0,185,255)
            cv2.rectangle(frame,(x,y),(x+s-1,y+s-1),color,2)
            display = cv2.copyMakeBorder(frame,94,40,0,0,cv2.BORDER_CONSTANT,value=(35,26,20))
            if reader.top:
                cv2.putText(display,reader.top,(14,78),cv2.FONT_HERSHEY_SIMPLEX,.60,(246,206,115),1,cv2.LINE_AA)
            cv2.putText(display,label,(14,46),cv2.FONT_HERSHEY_SIMPLEX,1.2,color,2,cv2.LINE_AA)
            hint = 'Place hand in square' if label in ('No hand','Recenter') else 'Hold sign steady'
            if valid:
                hint = 'Hand shape correction' if reader.raw and np.mean(reader.raw,axis=0).argmax()!=LETTERS.index(label) else 'Stable sign'
            if time.monotonic() < until:
                hint = message
            cv2.putText(display,hint,(235,40),cv2.FONT_HERSHEY_SIMPLEX,.58,(230,230,230),1,cv2.LINE_AA)
            cv2.putText(display,'1: learn A   2: learn C   B: background   Q: quit',(14,len(display)-13),
                        cv2.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1,cv2.LINE_AA)
            cv2.imshow(title,display)
            key = cv2.waitKey(1)&255
            if key in (27,81,113) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                break
            if key in (49,50):
                message = reader.matcher.save('A' if key==49 else 'C')
                until = time.monotonic()+2
                reader.reset()
            if key in (66,98):
                reader.calibrate(roi)
    finally:
        cap.release()
        gate.close()
        cv2.destroyAllWindows()

if __name__=='__main__':
    main()
