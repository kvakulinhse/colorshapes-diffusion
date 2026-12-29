"""ColorShapes v2. RGB images and four counts in ORDER."""
from itertools import product
from random import Random
import numpy as np

ORDER = ('red_rings','blue_rings','red_triangles','blue_triangles')
RGB = np.array([[0,0,0],[255,0,0],[0,0,255]], dtype=np.uint8)
Y,X = np.ogrid[-6:7,-6:7]
D = X*X+Y*Y
RING = (D<=36)&(D>9)
MASKS = (RING, abs(X)<=np.array([-1,0,1,1,2,2,3,3,4,4,5,5,6])[:,None])
assert [m.sum() for m in MASKS]==[84,84]
ALL = tuple(c for c in product(range(9),repeat=4) if 1<=sum(c)<=8)
# Hold out mixed conditions, retaining all individual counts in training.
def _split():
    rng = Random(737)
    out = {(2,2,2,2)}
    for n in range(3,9):
        pool = [c for c in ALL if sum(c)==n and max(c)<n and c not in out]
        out.update(rng.sample(pool, round(len(pool)*.12)))
    return tuple(sorted(out))
OOD = _split()
TRAIN = tuple(c for c in ALL if c not in OOD)

def render(c, seed):
    """Return palette indices, shape [64,64]."""
    c = tuple(c)
    if c not in ALL:
        raise ValueError('Expected four nonnegative integer counts totaling 1..8')
    rng = Random(int(seed))
    types = [k for k,count in enumerate(c) for _ in range(count)]
    rng.shuffle(types)
    a = np.zeros((64,64),np.uint8)
    centers = []
    for k in types:
        for _ in range(500):
            y,x = rng.randrange(7,57),rng.randrange(7,57)
            if all(max(abs(y-v),abs(x-u))>=15 for v,u in centers):
                break
        else:
            return render(c, int(seed)+10**17)
        centers.append((y,x))
        a[y-6:y+7,x-6:x+7][MASKS[k//2]] = 1+k%2
    return a

class ColorShapes:
    """Map-style PyTorch dataset. No disk cache needed."""
    def __init__(self, split='train', per_count=None, seed=42):
        if split not in ('train','val','ood'):
            raise ValueError(split)
        self.split = split
        self.seed = int(seed)
        if split=='ood':
            self.conditions = list(OOD) * (10 if per_count is None else per_count)
            return
        rng = Random(self.seed*10 + int(split=='val'))
        count = (5000 if split=='train' else 200) if per_count is None else per_count
        self.conditions = []
        for n in range(1,9):
            pool = [c for c in TRAIN if sum(c)==n]
            rng.shuffle(pool)
            self.conditions.extend(pool[i%len(pool)] for i in range(count))
        rng.shuffle(self.conditions)

    def __len__(self):
        return len(self.conditions)

    def raw(self,i):
        if not 0<=i<len(self):
            raise IndexError(i)
        c = self.conditions[i]
        return render(c, (self.seed*3+('train','val','ood').index(self.split))*10**9+i), c

    def __getitem__(self,i):
        import torch
        a,c = self.raw(i)
        x = RGB[a].transpose(2,0,1).astype(np.float32)/127.5-1
        return torch.from_numpy(x), torch.tensor(c,dtype=torch.long)

class SavedColorShapes(ColorShapes):
    """Fixed, deduplicated benchmark. Load one split into RAM."""
    def __init__(self, split='train', root=None):
        from pathlib import Path
        if split not in ('train','val','ood'):
            raise ValueError(split)
        self.split = split
        root = Path(__file__).parent if root is None else Path(root)
        with np.load(root/(split+'.npz')) as data:
            self.images = data['images']
            self.conditions = data['conditions']
            assert np.array_equal(data['palette'], RGB)

    def raw(self,i):
        return self.images[i], self.conditions[i]

