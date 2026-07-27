#include <algorithm>
#include <cassert>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <tuple>
#include <unordered_set>
#include <vector>
#include <queue>
#include <map>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <random>
#include <chrono> 
using namespace std;
/**
 * Compute edge weights/costs on the largest connected component of a subset
 * of nodes in a 2D grid graph, flattened 1D array of nodes:
 *   - n is the row width,
 *   - N is the total number of grid nodes.
 *
 * Parameters
 * ----------
 * nodecount2:
 *     Number of candidate nodes. 
 *
 * nodes2:
 *     Candidate node indices.
 *
 * n:
 *     Width of the 2D grid.
 *
 * N:
 *     Total number of nodes in the grid.
 *
 * remcap:
 *     Checks if capacity lies between
 *     10% and 90% of the size of the largest connected component.
 *
 * Delta:
 *     Capacity Parameter.
 * 
 * Returns
 * -------
 * map<pair<int,int>, double>
 *     A map from graph edges to weights.
 *     Edge keys are stored as ordered node pairs `(min_node, max_node)`.
 *
 *     The special key `(-1, -1)` stores either:
 *       - the size of the largest connected component, if valid,
 *       - or `-1`, if an infeasibility/connectivity check fails.
 */

map<pair<int,int>, double> calc_weights(int nodecount2,const std::vector<int>&  nodes2,int n,int N, double remcap, int Delta){
    set<int> orderednodes2;
    /*
     * Store all input nodes in an ordered set for membership tests.
     */
    for (int ele : nodes2) {
        orderednodes2.insert(ele);
    }
    map<pair<int,int>,double> addcost; // store output edges
    set<int> checkednodes;
    int bestcount=0; // stores largest connect component found
    int current;
    int neighbour;
    vector<int> visited(N,0); //visited[node]=0 -> not visited. visited[node] = i+1 where i is index in nodes2
    int bestsizednode=0;
    
    for (int i= 0; i< nodecount2;i++) {
        // First pass finds connected components in nodes2 and keeps the largest - grid neighbor adjacency
        if (visited[nodes2[i]]==0) {
            int checkedcount = 1;
            queue<int>myqueue;
            myqueue.push(nodes2[i]);
            visited[nodes2[i]]=i+1;
      
            while(!myqueue.empty()){
                current = myqueue.front();
                myqueue.pop();
                neighbour=current+1; // right neighbor
                if (orderednodes2.count(neighbour)>0 and neighbour%n!=0 and visited[neighbour]==0) {
                    myqueue.push(neighbour);
                    visited[neighbour]=i+1;
                    checkedcount++;

                }
                neighbour=current-1; // left neighbor
                if (orderednodes2.count(neighbour)>0 and current%n!=0 and visited[neighbour]==0) {
                    myqueue.push(neighbour);
                    visited[neighbour]=i+1;
                    checkedcount++;
    

                }
                neighbour=current+n; // down neighbor
                if (orderednodes2.count(neighbour)>0 and neighbour<N and visited[neighbour]==0) {
                    myqueue.push(neighbour);
                    visited[neighbour]=i+1;
                    checkedcount++;
         
                }
                neighbour=current-n; // up neighbor
                if (orderednodes2.count(neighbour)>0 and neighbour>=0 and visited[neighbour]==0) {
                    myqueue.push(neighbour);
                    visited[neighbour]=i+1;
                    checkedcount++;
         
                }
            }
						// update if checked component is greater than best
            if (checkedcount>bestcount) {
                bestcount = checkedcount;
                bestsizednode=i;
                
            }
        }
    }
    int nodecount=bestcount; // size of largest connected component
    vector<int> nodes;
    // extract largest connected component
    for (int i =0; i<N;i++) {
        if (visited[i]== bestsizednode+1) {
            nodes.push_back(i);
        }
    }
		/*
		* Feasibility check. 
    * remcap too small or large => status = -1;
    * otherwise key (-1,-1) = component size.
    */
    if (0.1*nodecount> remcap or 0.9*nodecount< remcap) {
        addcost[make_pair(-1,-1)]=-1;
    } else {
        addcost[make_pair(-1,-1)]=nodecount;
    }
    
    // store largest nodes in set
    set<int> orderednodes;
    for (int ele : nodes) {
        orderednodes.insert(ele);
    }

    /*
     * Initialize direct grid-edge costs.
     *
     * For every node in the largest connected component, add cost 2 for:
     *   - horizontal edge to node + 1, if that node is in the component,
     *   - vertical edge to node + n, if that node is in the component.
     *
     * Only right/down edges are initialized to avoid duplicate undirected edges.
     */
    for (int i=0;i<nodecount;i++) {
        if (orderednodes.count(nodes[i]+1)>0 and (nodes[i]+1)%n>0) {
            addcost[make_pair(nodes[i],nodes[i]+1)]=2;
        }
        if (orderednodes.count(nodes[i]+n)>0 and (nodes[i]+n)<N) {
            addcost[make_pair(nodes[i],nodes[i]+n)]=2;
        }
    }
    // Randomness for Breadth-first-search  
    auto rng = std::default_random_engine {};
    rng.seed(25092025); 
    queue<int>evenqueue;
    queue<int>oddqueue;
    /* 
		 * Main loop: 
     * For each node in the largest connected component, use it as
     * root, create a predecessor tree, then accumulate subtree sizes
     * into edge weights. 
     */
    for (int i=0;i<nodecount;i++) {
        int mode =0;
        vector<int> prevvec(N,-1); // predecessory of v in BFS tree; -1 => unvisited
        priority_queue<pair<int,int>> prio; // stores (level, node) with larger levels processed first
        vector<int> children(N,1); // stores subtree size rooted at v
        
        // Start BFS from node i
        evenqueue.push(nodes[i]);
        prevvec[nodes[i]]= nodes[i];
        int count =1;
        int level =1;
        /*
         * Randomized BFS
         * Alternate between even and odd queue. 
				 * New nodes are shuffled before put into next queue. 
         */ 
        while(!evenqueue.empty() or !oddqueue.empty()){
            
            vector<int> tempvec;
            if (mode==0) {
                  // Process on layer from evenqueue
									while (!evenqueue.empty()){
                    current = evenqueue.front();
                    evenqueue.pop();
                    
                    // right
                    neighbour=current+1;
                    if (neighbour%n>0 and orderednodes.count(neighbour)>0 and prevvec[neighbour]==-1) {
                        prevvec[neighbour]=current;
                        tempvec.push_back(neighbour);
                        prio.push(make_pair(level,neighbour));
                        count++;
                    }
										// left
                    neighbour=current-1;
                    if (current%n>0 and orderednodes.count(neighbour)>0 and prevvec[neighbour]==-1) {
                        prevvec[neighbour]=current;
                        tempvec.push_back(neighbour);
                        prio.push(make_pair(level,neighbour));
                        count++;
                    }
										// down
                    neighbour=current+n;
                    if (neighbour<N  and orderednodes.count(neighbour)>0 and prevvec[neighbour]==-1) {
                        prevvec[neighbour]=current;
                        tempvec.push_back(neighbour);
                        prio.push(make_pair(level,neighbour));
                        count++;
                    }
										// up
                    neighbour=current-n;
                    if (neighbour>=0 and orderednodes.count(neighbour)>0 and prevvec[neighbour]==-1) {
                        prevvec[neighbour]=current;
                        tempvec.push_back(neighbour);
                        prio.push(make_pair(level,neighbour));
                        count++;
                    }
                    
                }
								// Randomize order of next layer 
                std::shuffle(std::begin(tempvec), std::end(tempvec), rng);
                for (const auto& e : tempvec) {
                    oddqueue.push(e);
                }
                mode=1;
                level++;
            } else { 
								// Now do oddqueue, move nodes to even queue. 
                while (!oddqueue.empty()){
                    current = oddqueue.front();
                    oddqueue.pop();
                    //right
                    neighbour=current+1;
                    if (neighbour%n>0 and orderednodes.count(neighbour)>0 and prevvec[neighbour]==-1 ) {
                        prevvec[neighbour]=current;
                        tempvec.push_back(neighbour);
                        prio.push(make_pair(level,neighbour));
                        count++;
                    }
										// left
                    neighbour=current-1;
                    if (current%n>0 and orderednodes.count(neighbour)>0 and prevvec[neighbour]==-1 ) {
                        prevvec[neighbour]=current;
                        tempvec.push_back(neighbour);
                        prio.push(make_pair(level,neighbour));
                        count++;
                    }
										// down
                    neighbour=current+n;
                    if (neighbour<N and orderednodes.count(neighbour)>0 and prevvec[neighbour]==-1 ) {
                        prevvec[neighbour]=current;
                        tempvec.push_back(neighbour);
                        prio.push(make_pair(level,neighbour));
                        count++;
                    }
										// up
                    neighbour=current-n;
                    if (neighbour>=0 and orderednodes.count(neighbour)>0 and prevvec[neighbour]==-1 ) {
                        prevvec[neighbour]=current;
                        tempvec.push_back(neighbour);
                        prio.push(make_pair(level,neighbour));
                        count++;
                    
                    }
                }
								// Randomize order of next layer
                std::shuffle(std::begin(tempvec), std::end(tempvec),rng);
                for (const auto& e : tempvec) {
                    evenqueue.push(e);
                }
                mode=0;
                level++;
            }
        }
				// Mark as infeasible if all nodes in component not reached 
        if (count<nodecount) {
            addcost[make_pair(-1,-1)] = -1;
        }
        // Process BFS nodes from deep -> shallow, add subtree count to edge connecting to predecessory
        while (!prio.empty()) {
            current = prio.top().second;
            int currlvl = prio.top().first;
            prio.pop();
						// Store undirected edge using sorted endpoint order. 
            int mymin = min(current,prevvec[current]);
            int mymax = max(current,prevvec[current]);
            if (Delta+currlvl>currlvl) {  
                if (currlvl >1) {
                    addcost[make_pair(mymin,mymax)] =  addcost[make_pair(mymin,mymax)] + children[current];
                } else {// Subtrace 1 for edges adjacent to root. 
                    addcost[make_pair(mymin,mymax)] =  addcost[make_pair(mymin,mymax)] + children[current]-1;
                }
            } 
						// Accumulate subtree size into predecessory
            children[prevvec[current]] = children[prevvec[current]] + children[current];
   
        }
    }
    return addcost;
}
/*
 * pybind11 module definition: 
 * creates Python extension module named `calc_weights'
 */ 
PYBIND11_MODULE(calc_weights, m) {
    m.doc() = "pybind11 example plugin"; 
    m.def("calc_weights", &calc_weights, "calc_weights");
}
