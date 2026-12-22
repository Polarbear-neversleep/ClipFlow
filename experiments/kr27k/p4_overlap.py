"""Exact multiset check of all unsealed 1K ordinary events under shared IDs."""
import json
import pandas as pd
import numpy as np
from clipflow.data.partition import ROOT,DATA,FIRST,LAST,SEAL,OFFSET,MS

def check():
    small=pd.read_parquet('data/events.parquet',filters=[('date','<',SEAL),('is_rand','=',0)])
    day=(small.time_ms+OFFSET)//MS
    kept=small[day.between(FIRST,LAST)]
    count=0
    for d in range(FIRST,LAST+1):
        x=small[day==d]
        y=pd.read_parquet(ROOT/f'{d}.parquet',filters=[('user_id','<',1000)])
        def sorted_frame(z):
            return z.sort_values(list(small.columns),ignore_index=True)[small.columns]
        pd.testing.assert_frame_equal(sorted_frame(x),sorted_frame(y),check_exact=True)
        count+=len(y)
    ids=kept.video_id.unique()
    def indexed(p):
        return pd.read_parquet(p,columns=['video_id','author_id','tag','video_duration']).set_index('video_id').reindex(ids).fillna(-1)
    a=indexed('data/items.parquet')
    b=indexed(DATA/'video_features_basic_27k.parquet')
    mismatch={k:int((a[k]!=b[k]).sum()) for k in a}
    result=dict(matching_rows=count,active_users=int(kept.user_id.nunique()),
                unique_videos=len(ids),feature_mismatch=mismatch)
    print(result)
    (ROOT/'overlap.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    check()
