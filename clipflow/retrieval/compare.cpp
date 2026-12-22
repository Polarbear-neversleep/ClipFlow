#include <vector>
#include <algorithm>
#include <cmath>
using namespace std;
using ll=long long;
// A small open-addressing map per request. Ignore missing source slots (-1).
extern "C" void evaluate(int n,int k,int mode,int quota,const int *lists,const int *off,
                         const int *truth,double *result,int *emit){
    #pragma omp parallel for
    for(int i=0;i<n;i++){
        int key[1024],base[1024]={},queue[1024],len=0;
        double score[1024]={};
        fill(key,key+1024,-1);
        auto lookup=[&](int v){
            unsigned p=(unsigned(v)*2654435761u)>>22;
            while(key[p]!=-1 && key[p]!=v)p=(p+1)&1023;
            key[p]=v;
            return int(p);
        };
        auto list=[&](int src,int j){return lists[(src*n+i)*100+j];};
        auto hit=[&](int v){return binary_search(truth+off[i],truth+off[i+1],v);};
        for(int r=0;r<100;r++)base[lookup(list(0,r))]=1+r;
        auto add=[&](int v,double w){
            if(v<0)return;
            int p=lookup(v);
            if(!score[p])queue[len++]=p;
            score[p]+=w;
        };
        if(mode==0){ // source, unfilled positions never count
            for(int r=0;r<100;r++)add(list(1,r),1.);
        }else if(mode==1){
            // Keep the author's 10 slots; replace only positions 90-q .. 89.
            for(int r=0;r<90-quota;r++)add(list(0,r),1.);
            for(int r=0;r<100 && len<90;r++)
                for(int j=1;j<k && len<90;j++){
                    int v=list(j,r);
                    if(v>=0 && !base[lookup(v)])add(v,1.);
                }
            for(int r=90;r<100;r++)add(list(0,r),1.);
            for(int r=90-quota;r<90 && len<100;r++)add(list(0,r),1.);
        }else if(mode==2){
            for(int j=0;j<k;j++)for(int r=0;r<100;r++)add(list(j,r),1./(61+r));
            stable_sort(queue,queue+len,[&](int a,int b){return score[a]>score[b];});
        }else if(mode==5){ // Preserve the tower head and the protected author slots.
            int anchor[100],cnt=0;
            bool fixed[1024]={};
            auto push=[&](int v){
                int p=lookup(v);
                if(!fixed[p] && cnt<100){anchor[cnt++]=v;fixed[p]=true;}
            };
            for(int r=0;r<90;r++)push(list(1,r));
            for(int r=90;r<100;r++)push(list(0,r));
            for(int r=90;r<100;r++)push(list(1,r));
            for(int r=0;r<90-quota;r++)add(anchor[r],1.);
            for(int r=0;r<100 && len<90;r++)
                for(int j=2;j<k && len<90;j++){
                    int v=list(j,r);
                    if(v>=0 && !fixed[lookup(v)])add(v,1.);
                }
            for(int r=90;r<100;r++)add(anchor[r],1.);
            for(int r=90-quota;r<90 && len<100;r++)add(anchor[r],1.);
        }else if(mode==4){ // Rank evidence only; no new candidates.
            for(int r=0;r<100;r++)add(list(0,r),1./(61+r));
            for(int j=1;j<k;j++)for(int r=0;r<100;r++){
                int v=list(j,r);
                if(v>=0 && base[lookup(v)])add(v,0.1/((k-1)*(61+r)));
            }
            stable_sort(queue,queue+len,[&](int a,int b){return score[a]>score[b];});
        }else{ // preserve fused head then append previously selected author route
            for(int r=0;r<90;r++)add(list(1,r),1.);
            for(int r=90;r<100;r++)add(list(0,r),1.);
            for(int r=90;r<100 && len<100;r++)add(list(1,r),1.);
        }
        double *x=result+i*10;
        int total=off[i+1]-off[i];
        double ideal=0;
        for(int r=0;r<min(10,total);r++)ideal+=1./log2(r+2);
        x[9]=min(100,len);
        for(int r=0;r<min(len,100);r++){
            int p=queue[r];
            if(emit)emit[i*100+r]=key[p];
            if(!hit(key[p]))continue;
            x[0]+=1./total;
            x[3]++;
            if(!base[p])x[4]++;
            if(r<10){
                x[1]+=1./total;
                x[2]+=1./(log2(r+2)*ideal);
                x[5]++;
                if(!base[p] || base[p]>10)x[6]++;
                if(!base[p])x[7]++;
            }
        }
        x[8]=x[3]>0;
    }
}
