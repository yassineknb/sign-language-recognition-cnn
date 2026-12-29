import numpy as np
from pathlib import Path
BASE = Path(__file__).resolve().parent / 'models'

def describe(points):
    # Wrist-relative coordinates, normalised by palm size.
    p = points - points[0]
    p /= max(np.linalg.norm(p[[5,9,13,17]],axis=1).mean(),1e-6)
    i,j = np.triu_indices(21,1)
    d = np.linalg.norm(p[i]-p[j],axis=1)
    return np.r_[p[:,0],p[:,1],p[:,2]*.6,d*.50].astype('float32')

def distances(feature,refs):
    mirror=feature.copy()
    mirror[:21]*=-1
    return np.minimum(*(np.sqrt(((refs-v)**2).mean(axis=-1)) for v in (feature,mirror)))

class PoseMatcher:
    def __init__(self, path=BASE/'personal.npz'):
        self.path = path
        self.refs = np.load(BASE/'poses.npy')
        self.personal = {}
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                self.personal = dict(z)
        self.recent = []

    def save(self,letter):
        if len(self.recent)<5:
            return 'Hold pose longer, retry'
        poses = np.stack(self.recent[-5:])
        if distances(poses[-1],poses).max()>.10:
            return 'Hold still, retry'
        other = 'C' if letter=='A' else 'A'
        if other in self.personal and distances(poses[-1],self.personal[other]).min()<.06:
            return 'Too close to '+other+' - retry'
        self.personal[letter] = poses
        np.savez_compressed(self.path,**self.personal)
        return 'Saved '+letter+' pose'

    def adjust(self, p, feature):
        self.recent = (self.recent+[feature])[-8:]
        d = distances(feature,self.refs).min(axis=1)
        best,second = np.argsort(d)[:2]
        winner = int(p.argmax())
        for letter,poses in self.personal.items():
            k = ord(letter)-65
            dist = distances(feature,poses).min()
            if dist < .065 and (winner in (0,2) or dist < .035 or best==k):
                return np.eye(26)[k]
        # Only override the CNN for a clear geometric match.
        if d[best]<.115 and d[best]<.78*d[second]:
            return np.eye(26)[best]
        if winner in (0,2):
            # A closed fist is closer to A/S/T than to an open C.
            if best in (0,18,19) and d[0]<.16 and d[0]<.62*d[2]:
                return np.eye(26)[0] if d[0]<=d[best]+.025 else np.zeros(26)
            if best==2 and d[2]<.16 and d[2]<.62*d[0]:
                return np.eye(26)[2]
            if d[winner]>.17 or d[winner]>1.5*d[best]:
                return np.zeros(26)
        return p
