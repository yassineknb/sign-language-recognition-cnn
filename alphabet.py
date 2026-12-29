"""Reconnaissance A-Z. Les scores combinés servent au classement, pas à estimer une probabilité."""
from collections import deque
import argparse, time
from commun import ROOT, MODEL, LETTERS, square, prepare, cv2, np
from poses import distances
from webcam_app import HandGate

class Detector:
    def __init__(self):
        self.primary=HandGate()
        self.retry=HandGate(.28,.35)

    def check(self,frame,box):
        reason=self.primary.check(frame,box)
        if not reason:
            self.feature=self.primary.feature
            return None
        x,y,s=box
        crop=cv2.resize(frame[y:y+s,x:x+s],(300,300))
        pad=cv2.copyMakeBorder(crop,55,55,55,55,cv2.BORDER_REPLICATE)
        for view in [pad,cv2.flip(pad,1)]:
            if not self.retry.check(view,(55,55,300)):
                self.feature=self.retry.feature
                return None
        return reason

    def close(self):
        self.primary.close()
        self.retry.close()

class Alphabet:
    def __init__(self,path=ROOT/'models'/'profil_az.npz'):
        self.refs=np.load(ROOT/'models'/'poses.npy')
        self.path=path
        self.user={}
        if path.exists():
            with np.load(path,allow_pickle=False) as profile:
                self.user=dict(profile)
        self.last=deque(maxlen=6)
        self.votes=deque(maxlen=6)

    def clear(self):
        self.last.clear()
        self.votes.clear()

    def learn(self,c):
        if len(self.last)<6:
            return 'Maintenir le signe puis reessayer'
        sample=np.stack(self.last)
        if distances(sample[-1],sample).max()>.065:
            return 'Main instable - reessayer'
        for other,refs in self.user.items():
            if other!=c and distances(sample[-1],refs).min()<.023:
                return 'Trop proche de '+other
        self.user[c]=sample
        np.savez_compressed(self.path,**self.user)
        self.clear()
        return 'Pose '+c+' enregistree'

    def combine(self,p,q,f):
        if not np.any(f):
            return np.zeros(26)
        dist=distances(f,self.refs).min(axis=1)
        for c,poses in self.user.items():
            k=LETTERS.index(c)
            dist[k]=min(dist[k],distances(f,poses).min()*.78)
        # Comparer les formes indépendamment de la position et de la main utilisée.
        near=dist.min()
        geom=np.exp(-(dist-near)/.023)
        geom/=geom.sum()
        visual=.45*p[:26]+.55*q
        if self.user and min(dist[LETTERS.index(k)] for k in self.user)<.035:
            return geom
        if p.argmax()==q.argmax() and min(p.max(),q.max())>.80:
            return visual
        if near>.18:
            return np.zeros(26)
        weight=.75 if near<.11 else .48
        scores=weight*geom+(1-weight)*visual
        if p[26:].sum()>.90 and near>.09:
            return np.zeros(26)
        return scores

    def update(self,p,q,f):
        self.last.append(f)
        score=self.combine(p,q,f)
        self.votes.append(score)
        avg=np.mean(self.votes,axis=0)
        k,j=avg.argsort()[-2:][::-1]
        if len(self.votes)<4:
            return 'Analyse...',avg
        stable=sum(v.argmax()==k and v[k]>.2 for v in self.votes)
        if stable<4 or score.argmax()!=k or score[k]<.2 or avg[k]<.30 or avg[k]-avg[j]<.10:
            return '?',avg
        return LETTERS[k],avg

def main():
    from tensorflow import keras
    ap=argparse.ArgumentParser()
    ap.add_argument('--camera',type=int,default=0)
    args=ap.parse_args()
    rgb=keras.models.load_model(ROOT/'models'/'asl_personnel_rgb.keras',compile=False)
    mono=keras.models.load_model(MODEL,compile=False)
    assert list(np.load(ROOT/'models'/'classes.npy')[:26])==list(LETTERS)
    matcher=Alphabet()
    gate=Detector()
    cap=cv2.VideoCapture(args.camera)
    title='ASL | Alphabet A-Z'
    until=0
    try:
        if not cap.isOpened():
            raise SystemExit('Webcam indisponible')
        while True:
            ok,frame=cap.read()
            if not ok:
                raise SystemExit('Lecture impossible')
            box,roi=square(frame)
            x,y,s=box
            reason=gate.check(frame,box)
            top=''
            if reason:
                matcher.clear()
                label='Aucune main' if reason=='No hand' else 'Recentrer'
            else:
                p=rgb(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB)[None].astype('float32'),training=False).numpy()[0]
                q=mono(prepare(roi)[None],training=False).numpy()[0]
                label,scores=matcher.update(p,q,gate.feature)
                if scores.max()>0:
                    top='Scores   '+'   /   '.join(f'{LETTERS[k]} {scores[k]:.2f}' for k in scores.argsort()[::-1][:3])
            color=(110,230,75) if len(label)==1 and label in LETTERS else (0,190,255)
            cv2.rectangle(frame,(x,y),(x+s-1,y+s-1),color,2)
            screen=cv2.copyMakeBorder(frame,94,45,0,0,cv2.BORDER_CONSTANT,value=(34,25,18))
            def write(t,x,y,size=.55,c=(235,235,235),w=1):
                cv2.putText(screen,t,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,w,cv2.LINE_AA)
            write(label,14,44,1.06,color,2)
            write(top or 'Placer la main dans le carre',14,77)
            write(msg if time.monotonic()<until else 'A-Z  |  '+str(len(matcher.user))+' poses ajoutees',265,38)
            write('Corriger : touche A-Z    |    Quitter : Echap',12,len(screen)-14)
            cv2.imshow(title,screen)
            key=cv2.waitKey(1)&255
            if key==27 or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                break
            if 65<=key<=90 or 97<=key<=122:
                msg=matcher.learn(chr(key).upper())
                until=time.monotonic()+2
    finally:
        cap.release()
        gate.close()
        cv2.destroyAllWindows()

if __name__=='__main__':
    main()
