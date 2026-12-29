from dataset import ColorShapes, TRAIN, OOD, ALL, RGB, ORDER, render, MASKS
from PIL import Image, ImageDraw
from scipy.ndimage import label, find_objects
import numpy as np
import hashlib, csv, math

def verify(a,c):
    lab,n = label(a>0,structure=np.ones((3,3)))
    assert n==sum(c)
    counts = [0]*4
    for j,box in enumerate(find_objects(lab),1):
        m = lab[box]==j
        h,w = m.shape
        assert w==13 and h in (12,13) and m.sum()==84
        assert np.array_equal(m,MASKS[int(h==12)][-h:])
        colors = a[box][m]
        assert np.all(colors==colors[0])
        counts[2*int(h==12)+int(colors[0])-1]+=1
    assert tuple(counts)==c

def main():
    assert not set(TRAIN)&set(OOD) and len(ALL)==len(TRAIN)+len(OOD)
    seen=set()
    sheet=Image.new('RGB',(4*144,8*156),'white')
    draw=ImageDraw.Draw(sheet)
    with open('labels.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['split','index',*ORDER,'N','H_bits'])
        for split in ('train','val','ood'):
            ds=ColorShapes(split)
            images=np.empty((len(ds),64,64),np.uint8)
            shown=[0]*9
            for i,c in enumerate(ds.conditions):
                a,_=ds.raw(i)
                retry=0
                while hashlib.sha256(a).digest() in seen:
                    retry+=1
                    a=render(c,10**14+len(seen)*10000+retry)
                seen.add(hashlib.sha256(a).digest())
                verify(a,c)
                images[i]=a
                n=sum(c)
                H=-sum(k/n*math.log2(k/n) for k in c if k)
                writer.writerow([split,i,*c,n,round(H,6)])
                if split=='train' and shown[n]<4 and (n!=1 or c[shown[n]]==1):
                    x,y=8+144*shown[n],6+156*(n-1)
                    sheet.paste(Image.fromarray(RGB[a]).resize((128,128),0),(x,y))
                    draw.text((x,y+130),str(c),fill='black')
                    shown[n]+=1
            np.savez_compressed(split+'.npz',images=images,conditions=np.array(ds.conditions),palette=RGB)
            print(split,len(ds),flush=True)
    sheet.save('ColorShapes_v2.png')

if __name__=='__main__':
    main()

