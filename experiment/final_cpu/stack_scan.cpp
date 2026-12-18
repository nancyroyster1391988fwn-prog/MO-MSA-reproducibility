#include <vector>
#include <algorithm>
// Each live list is already in temporal order. Strict comparison forbids
// passing a message through two simultaneous interactions.
extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
void scan(int n,int reps,int k,const int* seeds,
 const int* off,const int* edges,const int* groups,int* counts){
 std::vector<int> first(n,-2),seen;
 for(int r=0;r<reps;r++){
   seen.clear();
   for(int j=0;j<k;j++){first[seeds[j]]=-1;seen.push_back(seeds[j]);}
   for(int i=off[r];i<off[r+1];i++){
     int u=edges[3*i],v=edges[3*i+1],t=edges[3*i+2];
     if(first[u]!=-2 && first[u]<t && first[v]==-2){
       first[v]=t; seen.push_back(v);
     }
   }
   for(int x:seen){counts[8*r+groups[x]]++;first[x]=-2;}
 }
}
