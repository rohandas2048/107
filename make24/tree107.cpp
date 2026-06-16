#include <bits/stdc++.h>
using namespace std;

bool deDupe = true;
const int N = 8;
const double m = 0.00001; //margin of error
const int mm = 5; //negative log_10 of above
const int mmm = 100000; //1/m
int n;
double rx; double ry;
// vector<vector<int>> trees;
bool printSolns;
vector<vector<vector<int>>> treesTemp((1 << (N-1))-1); //trees based on initial partition
vector<vector<vector<int>>> trees((1 << (N-1))-1);
vector<vector<vector<pair<pair<int,int>,pair<int,int>>>>> constraints ((1<<(N-1))-1);
vector<int> tree(N,-1);
vector<int> inpt(N,0);
vector<vector<int>> permutations;
int cnt = 0;
vector<vector<vector<vector<int>>>> signs(2);
set<string> solSet;
//[0,1] for + and -; the partition length; the partition number; the vector of possible sign choices

int nS = 0;
//Number of trees for N=8 is 319, across 55 of the partitions. also, number for N=9 is 972
//365 trees if we don't prune by size comparison (for n=8)
//261 fully pruned trees
//note: 33 of the 319 trees are binary, which causes the most (*) trouble in picking between + and -, between * and /
//hardcode the two trees for 42, which begins with four pairs. the only two continuations are continuing perfect pairs and immediately combining all 4; in either case, we can sort the four initial pairs.
//also precompute for each partition of the starting 8 (stored by binary numbers up to 126) the list of permutations that we consider

//worst case: 25724160 pairs of tree and permutation, for n=8. 1078560 for n=7.

//number of solution trees being computed for all distinct inputs::
//n=7: 66410464 ~ 6.6*10^7.
//n=8: 3920482240 ~ 3.9*10^9
//this also roughly gives the ratios

//new, unbugged and further pruned numbers:
//n=7: 47357276 ~ 4.7*10^7
//n=8: 3318204288 ~ 3.3*10^9

int numSolns=0;

string shorten (double x) {
    x = max(x, -x);
    x += m/10;
    double y = x * mmm;
    int z = trunc(y);
    int a = z / mmm;
    int b = z % mmm;
    if (b < 10) b = 0;
    if (b > mmm-10) {b = 0; a++;}
    string tsb = to_string(b);
    while (tsb.length() < mm) tsb = "0" + tsb; //avoids printing 1/12 as 0.83, etc.
    string ret = to_string(a) + (b == 0 ? "" : ("." + tsb));
    return ret;
}

int sd (int z) {
    int ret = 0;
    while (z > 0) {
        ret += z & 1;
        z = z >> 1;
    }
    return ret;
}

void findPermutations (int nl, vector<int> permutation, const set<int> &unseenStatic, set<int> unseen) {//nl: numbers left.
    if (nl==0) {
        for (int i = 0; i < n; i++) for (int j = i+1; j < n; j++) {
            if (permutation[i] > permutation[j] && inpt[permutation[i]] == inpt[permutation[j]]) return;
        } //~95% of the time there are duplicates, so almost always prunes by a good factor
        permutations.push_back(permutation); 
        return;
    }
    for (int i: unseenStatic) {
        permutation[n-nl] = i;
        unseen.erase(i);
        findPermutations(nl-1, permutation, unseen, unseen);
        unseen.insert(i);
    }
}

void findTrees (int curSize, int curLevel, const vector<int> curInfo) { //curlevel: 0 on initial call, increases by 1. curinfo size = cursize
    if (curSize == 1) {
        // trees.push_back(tree);
        treesTemp[tree[0]].push_back(tree);
        return;
    }
    
    for (int z = 0; z < (1 << (curSize - 1))-1; z++) {//decides the new partition
        // int nC = 1; //new current size
        // int zc = z; while (zc > 0) {
        //     nC += zc & 1;
        //     zc = zc >> 1;
        // }
        int nC = 1+sd(z);
        vector<int> nextInfo(nC);
        // tree[curLevel] = z;
        nextInfo[0] = 1;
        bool cont = true;
        int prevBT = -1;
        int cur = 0;
        for (int i = 1; i < curSize && cont; i++) {
            int bt = (z >> (i-1)) & 1;
            if (bt == 0 && (curInfo[i-1] < curInfo[i])) {
                cont = false;
                continue; //sorting convention to partially enforce unordered. sorting convention: larger depths are on the left
            }
            if (curInfo[i-1] > 1 && (bt == 1 && (i==1 || prevBT == 1))) {
                cont = false;
                continue; //enforces that something in action stays in action
            }
            cur += bt;
            nextInfo[cur]++;
            prevBT = bt;
        }
        // if (curInfo[curSize - 1] == 1 && prevBT == 1) cont=false; //final enforcement of newton's 107th law
        if (curInfo[curSize - 1] > 1 && prevBT == 1) cont=false; //pretty sure that was a typo
        if (!cont) continue;

        tree[curLevel] = z;
        findTrees (nC, curLevel + 1, nextInfo);
        tree[curLevel] = -1;
    }
}

void treePruning () {
    for (int z = 0; z < (1<<(N-1)); z++) for (auto t: treesTemp[z]) {
        if (z==0) {
            trees[0].push_back(t);
            constraints[0].push_back({});
            continue;
        }
        set<pair<int, pair<int,int>>> equalPairs; //pairs that are merged and identical; 2nd floor (index 1) or below. floor #, then the two indices among the floor.

        // int s = t.size();
        int s = 0;
        while (t[s] != -1) s++;
        //in theory, this means s should be the number of levels excluding the final with only one number.
        vector<vector<int>> sorts (s);
        vector<vector<int>> parents (s); //[i][j]: parent of the jth member of level i, 0 indexed.
        sorts[0].resize(n);
        parents[0].resize(n);
        for (int i = 1; i < s; i++) sorts[i].resize(sd(t[i-1])+1);
        for (int i = 0; i < n; i++) sorts[0][i] = 0;
        for (int i = 1; i < s; i++) parents[i].resize(sd(t[i-1])+1);
        //initialize parents
        // int cD = n;
        for (int i = 0; i < s; i++) {
            parents[i][0] = 0;
            // int nCD = 0;
            for (int j = 1; j < parents[i].size(); j++) { //previously, j < cD
                parents[i][j] = parents[i][j-1];
                if ((t[i]>>(j-1))&1) { //changed z to t[i], whcih should be a correct change
                    parents[i][j]++;
                    //  nCD++;
                }
            }
            // cD = nCD;
        }
        //create sorts, and store equal pairs
        for (int i = 1; i < s; i++) {
            int pS = ((i==1) ? n : sd(t[i-2])+1);
            vector<pair<pair<int,int>, int>> tmp(parents[i-1][pS-1] + 1); //depth, binary (or rather base 8) concat of children sorts; z itself
            int idx = 0;
            for (int j = 0; j < tmp.size(); j++) {
                tmp[j].second = j;
                int jd = 0; //depth/indegree of j
                int vance = 0; //depth/indegree of children (I couldn't think of a name and this was the first thing that came to mind)
                while (idx < pS && parents[i-1][idx] == j) {
                    jd++;
                    vance = (vance << 3) + sorts[i-1][idx];
                    idx++;
                }
                tmp[j].first.first = jd;
                tmp[j].first.second = vance;
            }
            sort(tmp.begin(), tmp.end());
            //note equal pairs if they have the same parent; build the actual sorts
            int cur = 0;
            sorts[i][tmp[0].second] = cur;
            // set<int> setEqual; //set of currently equal values
            for (int j = 1; j < tmp.size(); j++) {
                if (tmp[j].first.first == tmp[j-1].first.first && tmp[j].first.second == tmp[j-1].first.second) {
                    if (parents[i][tmp[j-1].second] == parents[i][tmp[j].second]) {
                        // if (setEqual.count(j-1)==1) {
                        //     for (int j2: setEqual) {
                        //         equalPairs.insert({i,{tmp[j2].second, tmp[j].second}});
                        //     }
                        // }
                        // else {
                        //     setEqual.clear();
                        //     setEqual.insert(j-1);
                        //     setEqual.insert(j);
                        // }
                        /* This stuff about setequal should be unnecessary; among equal, they are already sorted left to right, so we only need individual pairs to compare*/
                        equalPairs.insert({i, {tmp[j-1].second, tmp[j].second}});
                    }
                }
                else cur++;
                sorts[i][tmp[j].second] = cur;
            }
        }

        //by now, sorts should be fully made, and equal pairs should fully have been found.
        //first, we check that we added everything in correct order. we want the number on the left to have >= sorts value.
        bool works = true;
        for (int i = 1; i < s && works; i++) {
            for (int j = 1; j < parents[i].size() && works; j++) {
                if (parents[i][j-1] == parents[i][j] && sorts[i][j-1] < sorts[i][j]) works=false;
            }
        }

        if (!works) continue;

        trees[z].push_back(t);
        //now, we convert the equal pairs to the equal intervals.
        if (equalPairs.empty()) {
            constraints[z].push_back({});
            continue;
        }
        //we first create an ancestors array
        vector<vector<int>> ancestors(s);
        for (int i = 0; i < s; i++) ancestors[i].resize(n);
        for (int i = 0; i < s; i++) for (int j = 0; j < n; j++) {
            if (i==0) {
                ancestors[i][j] = j;
                continue;
            }
            ancestors[i][j] = parents[i-1][ancestors[i-1][j]];
        }
        vector<vector<int>> firstDescendant(s);
        for (int i = 0; i < s; i++) {
            int curLen = (i==0 ? n : (sd(t[i-1])+1));
            firstDescendant[i].resize(curLen+1);
            firstDescendant[i][curLen] = n;
            int idx = 0;
            if (i==0) {
                for (int j = 0; j < curLen; j++) firstDescendant[i][j] = j;
                continue;
            }
            for (int j = 0; j <= sd(t[i-1]); j++) {
                firstDescendant[i][j] = idx;
                while (idx < n && ancestors[i][idx] == j) {
                    idx++;
                }
            }
        }

        vector<pair<pair<int,int>,pair<int,int>>> cnstr;
        for (auto p: equalPairs) {
            int lvl = p.first;
            int a = p.second.first; int b = p.second.second;
            assert(a+1==b);
            cnstr.push_back({{firstDescendant[lvl][a], firstDescendant[lvl][b]-1}, {firstDescendant[lvl][b], firstDescendant[lvl][b+1]-1}});
        }
        constraints[z].push_back(cnstr);
    }
    return; 
}

void treeBinarySetup () {
    //bit of 0 denotes + or *. bit of 1 denotes - or /
    signs[0].resize(n-1); signs[1].resize(n-1);
    for (int i = 0; i < n-1; i++) {
        signs[0][i].resize((1 << (i+1))-1);
        signs[1][i].resize((1 << (i+1))-1);
    }

    //+-
    for (int i = 2; i <= n; i++) {
        for (int z = 0; z < ((1 << (i-1)) - 1); z++) {
            for (int x = 0; x < (1 << i); x++) {
                bool works = true;
                for (int j = 0; j < i && works; j++) {
                    if (((j==0) || ((z >> (j-1))&1)) && ((x>>j)&1)) works=false;
                }
                if (works) signs[0][i-2][z].push_back(x);
            }
        }
    }

    //*/
    for (int i = 2; i <= n; i++) {
        for (int z = 0; z < ((1 << (i-1)) - 1); z++) {
            for (int x = 0; x < (1 << i); x++) {
                bool seen0 = false;
                bool works = true;
                for (int j = 0; j < i && works; j++) {
                    if ((z>>(j-1))&1) {
                        if (!seen0) works=false;
                        else seen0 = false;
                    }
                    if (!((x>>j)&1)) seen0 = true;
                }
                if (!seen0) works=false;
                if (works) signs[1][i-2][z].push_back(x);
            }
        }
    }
}

void countIters () {
    long long res = 0;
    for (int z = 0; z < (1 << (n-1))-1; z++) {
        // for (auto t: trees[z]) {
        for (int idx = 0; idx < trees[z].size(); idx++) {
            long long contrib = 0;
            auto t = trees[z][idx];
            assert(t[0] == z);
            long long numPerm = 0;
            for (auto perm: permutations) {
                bool cont = true;
                for (int i = 1; i < n && cont; i++) {
                    if (((z>>(i-1))&1)==0 && perm[i-1]>perm[i]) cont = false;
                }
                if (!cont) continue;
                int mN[8][8]; //max numbers between a and b, inclusive. only exists for b>=a.
                for (int i = 0; i < n; i++) mN[i][i] = perm[i];
                for (int len = 1; len < n; len++) for (int i = 0; i + len < n; i++) {
                    mN[i][i+len] = max(mN[i][i], mN[i+1][i+len]);
                }
                for (auto p: constraints[z][idx]) {
                    if (mN[p.first.first][p.first.second] > mN[p.second.first][p.second.second]) cont=false;
                }
                if (!cont) continue;
                numPerm++;
            }
            for (int i = 0; i < 2; i++) {
                int iy = i; //a static copy
                int ix = 0;
                long long mt = 1; //multiplier for trees
                int nD = n;
                while (nD > 1) {
                    mt = mt * (signs[iy][nD-2][t[ix]].size());
                    nD = sd(t[ix++])+1;
                    iy=1-iy;
                }
                contrib += numPerm * mt;
            }
            res += contrib;
            // if (contrib > 13063680) {
            //     cout << "Higher contrib found" << endl;
            //     for (int i: t) cout << i << "\t";
            //     cout << endl;
            // }
        }
    }
    cout << res << endl;
}

void compute (int lvl, const int s, const vector<int> &t, const int idx, const vector<int> &tSize, const vector<vector<int>> &parents, vector<vector<double>> &nums, vector<int> &signChoices, int op) {
    for (int i = 0; i < tSize[lvl]; i++) nums[lvl][i] = max(nums[lvl][i], -nums[lvl][i]);
    if (lvl == s) {
        if (nums[s][0] < ry+m && nums[s][0] > rx-m) {
            //working solution!!
            if (!printSolns && !deDupe) numSolns++;
            else {
                string res = "";
                //print solutions (will implement later; this uses signchoices to essentially just add the working solution to a queue.)
                for (int i = 0; i<s; i++) {
                    string r = "";
                    for (int j = 0; j < tSize[i]; j++) {
                        r += shorten(nums[i][j]) + "\t";
                        if (j<tSize[i]-1 && ((t[i]>>j)&1)) r += "||\t";
                    }
                    res = res + r + "\n";
                }
                if (deDupe) {
                    if (!solSet.insert(res).second) return;
                }
                numSolns++;
            }
        }
        return;
    }
    for (int zz: signs[op][tSize[lvl]-2][t[lvl]]) {
        signChoices[lvl]=zz;
        for (int i = 0; i < tSize[lvl+1]; i++) nums[lvl+1][i]=op;
        bool cont = false;
        // for (int i = 0; i < tSize[lvl]&&!cont; i++) {
        for (int i = 0; i < tSize[lvl]; i++) {
            if ((zz>>i)&1) {
                if (op==1) {
                    if (nums[lvl][i] < m && nums[lvl][i] > -m) cont=true;
                    else nums[lvl+1][parents[lvl][i]] /= nums[lvl][i]; 
                }
                else nums[lvl+1][parents[lvl][i]] -= nums[lvl][i]; 
            }
            else {
                if (op==1) nums[lvl+1][parents[lvl][i]] *= nums[lvl][i]; 
                else nums[lvl+1][parents[lvl][i]] += nums[lvl][i]; 
            }
        }
        if (cont) continue;
        compute(lvl+1, s, t, idx, tSize, parents, nums, signChoices, 1-op);
    }
}

void solve () {
    for (int z = 0; z < (1 << (n-1))-1; z++) {
        for (int idx = 0; idx < trees[z].size(); idx++) {
            auto t = trees[z][idx];
            int s = 0;
            while (t[s] != -1) s++;

            vector<vector<int>> parents (s); //[i][j]: parent of the jth member of level i, 0 indexed.
            parents[0].resize(n);
            for (int i = 1; i < s; i++) parents[i].resize(sd(t[i-1])+1);
            //initialize parents; copied from tree pruning
            for (int i = 0; i < s; i++) {
                parents[i][0] = 0;
                for (int j = 1; j < parents[i].size(); j++) {
                    parents[i][j] = parents[i][j-1];
                    if ((t[i]>>(j-1))&1) {
                        parents[i][j]++;
                    }
                }
            }

            vector<int> tSize(s+1);
            tSize[0]=n;
            for (int i = 1; i < s; i++) tSize[i] = sd(t[i-1])+1;
            tSize[s]=1;
            vector<vector<double>> nums(s+1);
            for (int i = 0; i < s; i++) nums[i].resize(tSize[i]);
            nums[s].resize(1);

            for (auto perm: permutations) {
                bool cont = true;
                for (int i = 1; i < n && cont; i++) {
                    if (((z>>(i-1))&1)==0 && perm[i-1]>perm[i]) cont = false;
                }
                if (!cont) continue;
                int mN[8][8]; //max numbers between a and b, inclusive. only exists for b>=a.
                for (int i = 0; i < n; i++) mN[i][i] = perm[i];
                for (int len = 1; len < n; len++) for (int i = 0; i + len < n; i++) {
                    mN[i][i+len] = max(mN[i][i], mN[i+1][i+len]);
                }
                for (auto p: constraints[z][idx]) {
                    if (mN[p.first.first][p.first.second] > mN[p.second.first][p.second.second]) cont=false;
                }
                if (!cont) continue;
                for (int i = 0; i < n; i++) nums[0][i] = inpt[perm[i]];
                
                for (int op = 0; op < 2; op++) {
                    //call the function.
//int lvl, const int s, const vector<int> &t, const int idx, const vector<int> &tSize, const vector<vector<int>> &parents, vector<vector<double>> &nums, vector<int> &signChoices, int op
                    vector<int> signChoices(s);
                    compute(0, s, t, idx, tSize, parents, nums, signChoices, op);
                }
            }
        }
    }
}

int main () {
    freopen("tree107.in", "r", stdin);
    cout << "Do you want solutions printed? Enter 0 for no and 1 for yes." << endl;
    cin >> printSolns;
    cout << "Enter the number of cards, up to 8." << endl;
    cin >> n;
    cout << "Enter the target range." << endl;
    cin >> rx >> ry;
    cout << "Enter the " + to_string(n) + " numbers." << endl;
    freopen("tree107.out", "w", stdout);
    for (int i =0;i <n;i++) cin >> inpt[i];

    vector<int> triv(n,0);
    findTrees(n, 0, triv);
    treePruning(); 

    vector<int> permutation(n);
    set<int> unseen; for (int i = 0; i < n; i++) unseen.insert(i);
    findPermutations(n, permutation, unseen, unseen);

    treeBinarySetup();

    // countIters(); //useless, but gives us good information about the code

    solve();

    cout << "Number of solutions: " << numSolns << "\n" << endl;
    if (printSolns) for (string res: solSet) if (printSolns) cout << "Solution:\n"+res+"\n";
    return 0;
}

//note: if we want to prune */1 or +-0 in various spots, we can restrict it so a starting 0 or 1 can only do that if lvl+2>=s, or something like that.