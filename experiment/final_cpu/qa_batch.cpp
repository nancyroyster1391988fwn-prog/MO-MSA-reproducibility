#include <vector>
#include <algorithm>
#include <cstdint>
using U=uint64_t;
// One bit per seed set. Only propagate states from strictly earlier timestamps.
extern "C" __declspec(dllexport)
void batch(int n,int reps,int k,const U* init,const int* off,const int* edges,
           const int* groups,int* counts){
 std::vector<U> a(n), prior(n);
 std::vector<int> stamp(n);
 for(int r=0;r<reps;r++){
   std::copy(init,init+n,a.begin());
   std::fill(stamp.begin(),stamp.end(),-1);
   for(int i=off[r];i<off[r+1];i++){
     int u=edges[3*i],v=edges[3*i+1],t=edges[3*i+2];
     U mask=stamp[u]==t?prior[u]:a[u];
     if(stamp[v]!=t){prior[v]=a[v]; stamp[v]=t;}
     a[v]|=mask;
   }
   U bits[8][32]={};
   for(int i=0;i<n;i++){
     U carry=a[i]; U* b=bits[groups[i]];
     while(carry){U x=*b; *b++=x^carry; carry&=x;}
   }
   for(int g=0;g<8;g++)
    for(int j=0;(1LL<<j)<=n;j++){
     U w=bits[g][j];
     while(w){counts[(r*k+__builtin_ctzll(w))*8+g]+=1<<j; w&=w-1;}
    }
 }
}
