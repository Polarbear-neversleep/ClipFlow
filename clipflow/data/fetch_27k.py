"""Resumable local staging of the official 27K release, no second merged copy."""
from pathlib import Path
import sys, time, shutil, hashlib, concurrent.futures, requests

SIZE=9892191178
MD5='3e3c799a24e2d23a4d2c757fbf9adf59'
URL='https://zenodo.org/records/10439422/files/KuaiRand-27K.tar.gz?download=1'
BLOCK=64*1024**2

def download(base):
    base.mkdir(parents=True,exist_ok=True)
    final=base/'KuaiRand-27K.tar.gz'
    path=base/'download.tmp'
    marks=base/'blocks'
    if not final.exists():
        if not path.exists():
            if marks.exists() or shutil.disk_usage(base).free<SIZE+5*1024**3:
                raise RuntimeError('check staging directory or space')
            with path.open('xb') as f:
                f.truncate(SIZE)
        assert path.stat().st_size==SIZE
        marks.mkdir(exist_ok=True)
        def get(start):
            end=min(start+BLOCK,SIZE)
            mark=marks/str(start)
            if mark.exists():
                return
            pos=start
            for n in range(15):
                try:
                    with requests.get(URL,headers={'Range':f'bytes={pos}-{end-1}'},stream=True,timeout=(15,70)) as r:
                        r.raise_for_status()
                        if r.headers.get('Content-Range')!=f'bytes {pos}-{end-1}/{SIZE}':
                            raise ValueError('range')
                        with path.open('r+b') as f:
                            f.seek(pos)
                            for b in r.iter_content(262144):
                                if pos+len(b)>end:
                                    raise ValueError('overflow')
                                f.write(b)
                                pos+=len(b)
                    if pos==end:
                        mark.touch()
                        print(time.strftime('%H:%M:%S'),start,'ok',flush=True)
                        return
                except requests.RequestException as e:
                    print(type(e).__name__,pos,flush=True)
                    time.sleep(min(60,3*(n+1)))
            raise IOError(start)
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            list(pool.map(get,range(0,SIZE,BLOCK)))
    src=final if final.exists() else path
    h=hashlib.md5()
    with src.open('rb') as f:
        for chunk in iter(lambda:f.read(4194304),b''):
            h.update(chunk)
    if h.hexdigest()!=MD5 or src.stat().st_size!=SIZE:
        raise ValueError('invalid archive')
    if src!=final:
        src.rename(final)
    print('verified',MD5)

if __name__=='__main__':
    download(Path(sys.argv[1]))
