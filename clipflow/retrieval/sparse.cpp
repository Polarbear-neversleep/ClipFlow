#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;
using ll=long long;
// Inputs are sorted by user, then timestamp and video id. Both offsets have N+1 entries.
extern "C" void retrieve(int n,int m,const int *off,const int *v,const ll *ts,
                         const int *alloff,const int *allv,int *cf,int *tr,int cap){
    vector<int> ptr(m+1),owner(off[n]),index(off[n]),freq(m),last(m,-1);
    for(int u=0;u<n;++u) for(int j=off[u];j<off[u+1];++j){
        owner[j]=u; ++ptr[v[j]+1];
        if(last[v[j]]!=u){last[v[j]]=u; ++freq[v[j]];}
    }
    for(int i=0;i<m;++i) ptr[i+1]+=ptr[i];
    vector<int> cursor=ptr;
    for(int j=0;j<off[n];++j) index[cursor[v[j]]++]=j;
    vector<float> inv(m);
    for(int i=0;i<m;++i) inv[i]=1.f/sqrtf(max(1,freq[i]));
    #pragma omp parallel
    {
        vector<float> score(m),bridge(n);
        vector<int> touched,neighbors,stamp(m,-1);
        auto take=[](auto &keys,const auto &w,int k){
            auto cmp=[&](int a,int b){return w[a]!=w[b]?w[a]>w[b]:a<b;};
            if(int(keys.size())>k){
                nth_element(keys.begin(),keys.begin()+k,keys.end(),cmp);
                keys.resize(k);
            }
            sort(keys.begin(),keys.end(),cmp);
        };
        auto emit=[&](int *out){
            auto top=touched;
            take(top,score,100);
            copy(top.begin(),top.end(),out);
            for(int id:touched)score[id]=0;
            touched.clear();
        };
        auto add=[&](int id,float weight){
            if(score[id]<0)return;
            if(score[id]==0)touched.push_back(id);
            score[id]+=weight;
        };
        #pragma omp for schedule(dynamic,16)
        for(int u=0;u<n;++u){
            for(int j=alloff[u];j<alloff[u+1];++j)score[allv[j]]=-1;
            neighbors.clear();
            for(int j=off[u+1]-1;j>=max(off[u],off[u+1]-50);--j){
                int id=v[j],prev=-1;
                bool first=true;
                for(int s=j+1;s<off[u+1];++s)if(v[s]==id)first=false;
                for(int p=ptr[id];p<ptr[id+1];++p){
                    int a=index[p],b=owner[a];
                    if(b==u)continue;
                    if(first && prev!=b){
                        if(!bridge[b])neighbors.push_back(b);
                        bridge[b]+=inv[id]; prev=b;
                    }
                    for(int r=1;r<=5 && a+r<off[b+1];++r){
                        ll dt=ts[a+r]-ts[a];
                        if(dt>1800000)break;
                        if(dt>0)add(v[a+r],1.f/(r*(off[u+1]-j)));
                    }
                }
            }
            emit(tr+100*u);
            auto best=neighbors;
            take(best,bridge,cap);
            for(int b:best){
                for(int j=off[b];j<off[b+1];++j){
                    int id=v[j];
                    if(stamp[id]==b)continue;
                    stamp[id]=b;
                    add(id,bridge[b]*inv[id]);
                }
                for(int j=off[b];j<off[b+1];++j)stamp[v[j]]=-1;
            }
            emit(cf+100*u);
            for(int b:neighbors)bridge[b]=0;
            for(int j=alloff[u];j<alloff[u+1];++j)score[allv[j]]=0;
        }
    }
}
