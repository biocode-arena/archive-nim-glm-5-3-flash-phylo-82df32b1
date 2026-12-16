#include "phylo.h"

// ---------------- pairwise distances ----------------
void compute_distances(const Alignment& al, DistMat& dm) {
  const int n = al.n, npat = al.npat;
  dm.n = n;
  dm.d.assign((size_t)n * (n - 1) / 2, 0.0f);
  const uint32_t* pm = al.pmask.data();
  const double* w = al.patw.data();
  double minOverlap = std::max(8.0, 0.03 * al.totalW);
  double dcap = 3.0;
  int nstates = al.nstate;
#pragma omp parallel for schedule(dynamic, 2)
  for (int i = 1; i < n; i++) {
    const uint32_t* ri = pm + (size_t)i * npat;
    float* out = &dm.d[(size_t)i * (i - 1) / 2];
    for (int j = 0; j < i; j++) {
      const uint32_t* rj = pm + (size_t)j * npat;
      double dis = 0, ov = 0;
      int p = 0;
      for (; p + 8 <= npat; p += 8) {
        double d8 = 0, o8 = 0;
        for (int q = 0; q < 8; q++) {
          uint32_t a = ri[p + q], b = rj[p + q];
          uint32_t m = a & b;
          double wt = w[p + q];
          if (m) o8 += wt;
          else if (a && b) d8 += wt;
        }
        dis += d8; ov += o8;
      }
      for (; p < npat; p++) {
        uint32_t a = ri[p], b = rj[p];
        uint32_t m = a & b;
        double wt = w[p];
        if (m) ov += wt;
        else if (a && b) dis += wt;
      }
      double dval;
      if (ov < minOverlap) {
        dval = 1.75;  // too little shared signal
      } else {
        double pd = dis / (dis + ov);
        dval = (nstates == 4) ? (-0.75 * log(1.0 - 4.0 * pd / 3.0))
                              : (-0.95 * log(1.0 - 20.0 * pd / 19.0));
        if (!(dval >= 0)) dval = dcap;
        if (dval > dcap) dval = dcap;
      }
      out[j] = (float)dval;
    }
  }
}

// shared tree-building helpers
static void finish_tree(Tree& tr, int nextNode, int x, int y, int z,
                        const std::vector<std::vector<float> >* Dfull,
                        const std::vector<float>* Dpacked, int maxNodes) {
  auto getd = [&](int a, int b) -> double {
    if (Dfull) return (*Dfull)[(size_t)a * maxNodes + b];
    return 0;
  };
  (void)Dpacked;
  double dxy = getd(x, y), dxz = getd(x, z), dyz = getd(y, z);
  double lx = 0.5 * (dxy + dxz - dyz);
  double ly = 0.5 * (dxy + dyz - dxz);
  double lz = 0.5 * (dxz + dyz - dxy);
  if (lx < 1e-6 || !(lx > 0)) lx = 1e-6;
  if (ly < 1e-6 || !(ly > 0)) ly = 1e-6;
  if (lz < 1e-6 || !(lz > 0)) lz = 1e-6;
  int q = nextNode++;
  int r = nextNode++;
  tr.parent[x] = q; tr.parent[z] = q;
  tr.left[q] = x; tr.right[q] = z;
  tr.blen[x] = lx; tr.blen[z] = lz;
  tr.parent[q] = r; tr.parent[y] = r;
  tr.left[r] = y; tr.right[r] = q;
  tr.blen[q] = ly * 0.5; tr.blen[y] = ly * 0.5;
  tr.root = r;
  tr.nn = nextNode;
}

static void apply_merge(Tree& tr, int& nextNode, int bi, int bj, double li, double lj) {
  int u = nextNode++;
  tr.parent[bi] = u; tr.parent[bj] = u;
  tr.left[u] = bi; tr.right[u] = bj;
  tr.blen[bi] = li; tr.blen[bj] = lj;
}

// ---------------- full NJ ----------------
bool nj_tree(const DistMat& dm, Tree& tr, std::string& err) {
  const int n = dm.n;
  if (n < 3) { err = "need >= 3 taxa"; return false; }
  const int maxNodes = 2 * n - 2;
  std::vector<float> D((size_t)maxNodes * maxNodes, 0.0f);
#pragma omp parallel for schedule(dynamic, 8)
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      D[(size_t)i * maxNodes + j] = (i == j) ? 0.0f : dm.at(i, j);

  tr.initLeaves(n);
  std::vector<double> R(maxNodes, 0.0);
  std::vector<int> clusterSize(maxNodes, 1);
  std::vector<int> act;
  act.reserve(n);
  for (int i = 0; i < n; i++) {
    act.push_back(i);
    double s = 0;
    for (int j = 0; j < n; j++) if (j != i) s += dm.at(i, j);
    R[i] = s;
  }
  int nextNode = n;
  int m = n;
  while (m > 3) {
    double bestQ = 1e300;
    int bi = -1, bj = -1;
    const int na = (int)act.size();
#pragma omp parallel
    {
      double lbestQ = 1e300;
      int lbi = -1, lbj = -1;
#pragma omp for schedule(dynamic, 16) nowait
      for (int xx = 0; xx < na; xx++) {
        int i = act[xx];
        const float* Di = &D[(size_t)i * maxNodes];
        double Ri = R[i];
        double c = m - 2.0;
        for (int yy = xx + 1; yy < na; yy++) {
          int j = act[yy];
          double Q = c * Di[j] - Ri - R[j];
          if (Q < lbestQ) { lbestQ = Q; lbi = i; lbj = j; }
        }
      }
#pragma omp critical
      {
        if (lbestQ < bestQ) { bestQ = lbestQ; bi = lbi; bj = lbj; }
      }
    }
    if (bi < 0) { err = "NJ failed"; return false; }
    double dij = D[(size_t)bi * maxNodes + bj];
    double li = 0.5 * dij + (R[bi] - R[bj]) / (2.0 * (m - 2));
    double lj = dij - li;
    if (!(li > 0)) li = 1e-6;
    if (!(lj > 0)) lj = 1e-6;
    apply_merge(tr, nextNode, bi, bj, li, lj);
    int u = nextNode - 1;
    int szu = clusterSize[bi] + clusterSize[bj];
    double ru = 0;
    const int na2 = (int)act.size();
    for (int xx = 0; xx < na2; xx++) {
      int k = act[xx];
      if (k == bi || k == bj) continue;
      double dk = (clusterSize[bi] * D[(size_t)bi * maxNodes + k] +
                   clusterSize[bj] * D[(size_t)bj * maxNodes + k]) / szu;
      D[(size_t)u * maxNodes + k] = (float)dk;
      D[(size_t)k * maxNodes + u] = (float)dk;
      ru += dk;
      R[k] += dk - D[(size_t)bi * maxNodes + k] - D[(size_t)bj * maxNodes + k];
    }
    R[u] = ru;
    clusterSize[u] = szu;
    act.erase(std::remove(act.begin(), act.end(), bi), act.end());
    act.erase(std::remove(act.begin(), act.end(), bj), act.end());
    act.push_back(u);
    m--;
  }
  finish_tree(tr, nextNode, act[0], act[1], act[2], &D, nullptr, maxNodes);
  return true;
}

// ---------------- top-hits NJ ----------------
struct TophitState {
  int maxNodes, M1;
  std::vector<float> D;
  std::vector<double> R;
  std::vector<int> clusterSize;
  std::vector<char> active;
  std::vector<std::vector<int> > top;   // candidate lists (by distance)
  std::vector<int> visible;

  inline float d(int i, int j) const { return D[(size_t)i * maxNodes + j]; }
  void setd(int i, int j, float v) { D[(size_t)i * maxNodes + j] = D[(size_t)j * maxNodes + i] = v; }

  void insertTop(int u, int x, float dx) {
    auto& t = top[u];
    // keep sorted ascending by distance; simple insert
    if ((int)t.size() >= M1) {
      if (dx >= d(u, t.back())) return;
      t.pop_back();
    }
    int pos = (int)t.size();
    t.push_back(x);
    while (pos > 0 && d(u, t[pos - 1]) > dx) {
      t[pos] = t[pos - 1];
      t[pos - 1] = x;
      pos--;
    }
  }
  void rescanRow(int u) {
    top[u].clear();
    // full row scan
    for (int x = 0; x < maxNodes; x++) {
      if (x == u || !active[x]) continue;
      insertTop(u, x, d(u, x));
    }
    visible[u] = top[u].empty() ? -1 : top[u][0];
  }
};

bool nj_tree_tophits(const DistMat& dm, Tree& tr, std::string& err) {
  const int n = dm.n;
  if (n < 3) { err = "need >= 3 taxa"; return false; }
  const int maxNodes = 2 * n - 2;
  TophitState S;
  S.maxNodes = maxNodes;
  S.M1 = std::min(128, std::max(16, (int)(sqrt((double)n)) + 5));
  S.D.assign((size_t)maxNodes * maxNodes, 0.0f);
  S.R.assign(maxNodes, 0.0);
  S.clusterSize.assign(maxNodes, 1);
  S.active.assign(maxNodes, 0);
  S.top.assign(maxNodes, std::vector<int>());
  S.visible.assign(maxNodes, -1);
  const float* dmp = dm.d.data();
#pragma omp parallel for schedule(dynamic, 8)
  for (int i = 0; i < n; i++) {
    float* row = &S.D[(size_t)i * maxNodes];
    for (int j = 0; j < n; j++)
      row[j] = (i == j) ? 0.0f : dmp[(size_t)i * (i - 1) / 2 + j];
    S.active[i] = 1;
    double s = 0;
    for (int j = 0; j < n; j++) if (j != i) s += row[j];
    S.R[i] = s;
  }
  // initial top hits via random sample + full scan for sampled rows
  int M1 = S.M1;
  int nSamp = std::min(n, std::max(64, 2 * M1));
  std::vector<int> samp;
  {
    std::vector<int> perm(n);
    for (int i = 0; i < n; i++) perm[i] = i;
    unsigned seed = 12345;
    for (int i = n - 1; i > 0; i--) {
      seed = seed * 1103515245u + 12345u;
      int j = (int)((seed >> 8) % (unsigned)(i + 1));
      std::swap(perm[i], perm[j]);
    }
    samp.assign(perm.begin(), perm.begin() + nSamp);
  }
#pragma omp parallel for schedule(dynamic, 16)
  for (int ii = 0; ii < n; ii++) {
    int u = ii;
    // candidates: sample, or full row for sampled nodes
    if (u < n && std::binary_search(samp.begin(), samp.end(), u)) {
      S.rescanRow(u);
    } else {
      for (int s : samp) {
        if (s == u) continue;
        S.insertTop(u, s, S.d(u, s));
      }
    }
  }
  // triangle-inequality refinement
#pragma omp parallel for schedule(dynamic, 16)
  for (int ii = 0; ii < n; ii++) {
    int u = ii;
    std::vector<int> cands;
    int kn = std::min((int)S.top[u].size(), 16);
    for (int x = 0; x < kn; x++) cands.push_back(S.top[u][x]);
    float kth = S.top[u].size() >= (size_t)M1 ? S.d(u, S.top[u].back()) : 1e30f;
    for (int c : cands) {
      float duc = S.d(u, c);
      for (int x : S.top[c]) {
        if (x == u || !S.active[x]) continue;
        float bound = duc - S.d(c, x);
        if (bound >= kth) continue;
        float dx = S.d(u, x);
        if (dx < kth) {
          S.insertTop(u, x, dx);
          if (S.top[u].size() >= (size_t)M1) kth = S.d(u, S.top[u].back());
        }
      }
    }
    if (!S.top[u].empty()) S.visible[u] = S.top[u][0];
  }

  tr.initLeaves(n);
  int nextNode = n;
  int m = n;
  std::vector<int> act(n);
  for (int i = 0; i < n; i++) act[i] = i;
  while (m > 3) {
    // best visible pair
    double bestQ = 1e300;
    int bi = -1, bj = -1;
    const int na = (int)act.size();
    for (int xx = 0; xx < na; xx++) {
      int i = act[xx];
      int v = S.visible[i];
      if (v < 0 || !S.active[v]) {
        S.rescanRow(i);
        v = S.visible[i];
        if (v < 0) { err = "tophits: no visible"; return false; }
      }
      double Q = (m - 2.0) * S.d(i, v) - S.R[i] - S.R[v];
      if (Q < bestQ) { bestQ = Q; bi = i; bj = v; }
    }
    double dij = S.d(bi, bj);
    double li = 0.5 * dij + (S.R[bi] - S.R[bj]) / (2.0 * (m - 2));
    double lj = dij - li;
    if (!(li > 0)) li = 1e-6;
    if (!(lj > 0)) lj = 1e-6;
    apply_merge(tr, nextNode, bi, bj, li, lj);
    int u = nextNode - 1;
    S.active[bi] = S.active[bj] = 0;
    S.active[u] = 1;
    int szu = S.clusterSize[bi] + S.clusterSize[bj];
    double ru = 0;
    for (int xx = 0; xx < na; xx++) {
      int k = act[xx];
      if (k == bi || k == bj) continue;
      float dk = (S.clusterSize[bi] * S.d(bi, k) + S.clusterSize[bj] * S.d(bj, k)) / szu;
      S.setd(u, k, dk);
      ru += dk;
      S.R[k] += dk - S.d(bi, k) - S.d(bj, k);
    }
    S.R[u] = ru;
    S.clusterSize[u] = szu;
    // new candidate list for u from parents' lists
    {
      std::vector<int> pool;
      for (int x : S.top[bi]) pool.push_back(x);
      for (int x : S.top[bj]) pool.push_back(x);
      if (S.visible[bi] >= 0) pool.push_back(S.visible[bi]);
      if (S.visible[bj] >= 0) pool.push_back(S.visible[bj]);
      std::sort(pool.begin(), pool.end());
      pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
      S.top[u].clear();
      for (int x : pool) {
        if (x == u || !S.active[x]) continue;
        S.insertTop(u, x, S.d(u, x));
      }
      S.visible[u] = S.top[u].empty() ? -1 : S.top[u][0];
      // expert update
      for (int x : pool) {
        if (x == u || !S.active[x]) continue;
        float dxu = S.d(x, u);
        if (S.visible[x] < 0 || !S.active[S.visible[x]] || dxu < S.d(x, S.visible[x])) {
          S.visible[x] = u;
          S.insertTop(x, u, dxu);
        }
      }
    }
    act.erase(std::remove(act.begin(), act.end(), bi), act.end());
    act.erase(std::remove(act.begin(), act.end(), bj), act.end());
    act.push_back(u);
    m--;
  }
  finish_tree(tr, nextNode, act[0], act[1], act[2], &S.D, nullptr, maxNodes);
  return true;
}
