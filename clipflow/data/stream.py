"""Sequential, bounded-memory reader for concurrent staging, with MD5 release barrier."""
import io
import time
import hashlib
from clipflow.data.fetch_27k import BLOCK, SIZE, MD5


class Pending(io.RawIOBase):
    def __init__(self,base):
        self.final=base/'KuaiRand-27K.tar.gz'
        self.base=base
        self.pos=0
        self.h=hashlib.md5()

    def readable(self):
        return True

    def readinto(self,buf):
        if self.pos==SIZE:
            return 0
        mark=self.base/'blocks'/str(self.pos//BLOCK*BLOCK)
        start=time.monotonic()
        while not mark.exists() and not self.final.exists():
            if time.monotonic()-start>1800:
                raise TimeoutError(str(mark))
            time.sleep(2)
        count=min(len(buf),SIZE-self.pos,BLOCK-self.pos%BLOCK)
        # Do not retain an open handle across the final Windows file rename.
        try:
            file=self.final.open('rb') if self.final.exists() else (self.base/'download.tmp').open('rb')
        except FileNotFoundError:
            file=self.final.open('rb')
        with file:
            file.seek(self.pos)
            data=file.read(count)
        if len(data)!=count:
            raise IOError('short read')
        buf[:count]=data
        self.h.update(data)
        self.pos+=count
        return count

    def verify(self):
        while self.read(4<<20):
            pass
        if self.pos!=SIZE or self.h.hexdigest()!=MD5:
            raise ValueError('archive checksum mismatch; do not publish')
