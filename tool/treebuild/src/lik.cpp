#include "phylo.h"
#include <unordered_map>

// ================= Likelihood core =================
// Partial likelihoods per node in "eigen domain": d~[k] = sum_j W[j][k] p_raw[j]
// Node layout: [cat][k][site], sites contiguous (leading dim = chunk for blocks).
// Scaling: true = stored * 2^nsc (integer-valued scales in float).
// up2[u]: rest-of-tree partial seen at parent(u); up[u]: same seen at u.

namespace {

inline float fpow2(int k) {
  if (k > 120) k = 120;
  if (k < -120) k = -120;
  union { float f; uint32_t u; } v;
  v.u = (uint32_t)(k + 127) << 23;
  return v.f;
}
inline float fabsf_(float x) { return x < 0 ? -x : x; }

struct ThAcc {
  double logL = 0;
  std::vector<double> edge, nni1, nni2, bl0, bl1, bl2;
  std::vector<double> counts;
  void init(int nn, int ns) {
    edge.assign(nn, 0); nni1.assign(nn, 0); nni2.assign(nn, 0);
    bl0.assign(nn, 0); bl1.assign(nn, 0); bl2.assign(nn, 0);
    counts.assign((size_t)ns * ns, 0);
    logL = 0;
  }
};

struct Scratch {
  std::vector<flt> z1, z2;                   // ns*B
  std::vector<flt> raw;                      // ncat*ns*B
  std::vector<flt> Xr, Yr, Yt, Yb, T1, T2;   // ns*B
  std::vector<flt> maxs, scale;              // B
  std::vector<int> ks;                       // B
  void init(int ns, int ncat, int B) {
    z1.assign((size_t)ns * B, 0); z2.assign((size_t)ns * B, 0);
    raw.assign((size_t)ncat * ns * B, 0);
    Xr.assign((size_t)ns * B, 0); Yr.assign((size_t)ns * B, 0);
    Yt.assign((size_t)ns * B, 0); Yb.assign((size_t)ns * B, 0);
    T1.assign((size_t)ns * B, 0); T2.assign((size_t)ns * B, 0);
    maxs.assign(B, 0); scale.assign(B, 0); ks.assign(B, 0);
  }
};

struct Frame {
  flt* up2e = nullptr;      // [cat*k*chunk + s] eigen of rest-at-parent(u)
  flt* upe = nullptr;       // eigen of rest-at-u
  flt* sc2row = nullptr;    // per-site scale of up2e
  flt* scuRow = nullptr;    // per-site scale of upe
  const flt* sibDown = nullptr;
  const flt* sibSc = nullptr;
  int stateP = -1;
  bool atRoot = false;
};

}  // namespace

struct LikCore::Imp {
  std::vector<ThAcc> th;
  std::vector<Scratch> scr;
  std::vector<int> depth;
  int BLK = 128;
  static constexpr double LN2 = 0.6931471805599453;
  std::unordered_map<uint32_t, std::vector<flt> > leafCache;
};

LikCore::LikCore() : imp(nullptr) {}
LikCore::~LikCore() { delete imp; }

void LikCore::configure(const Tree& trIn, int npat_, double memBudgetBytes) {
  if (!imp) imp = new Imp();
  trp = const_cast<Tree*>(&trIn);
  npat = npat_;
  ns = M.ns;
  int nn = trIn.nn;
  // depths
  imp->depth.assign(nn, 0);
  int maxd = 0;
  std::vector<int> dq; dq.reserve(nn);
  dq.push_back(trIn.root);
  for (size_t qi = 0; qi < dq.size(); qi++) {
    int u = dq[qi];
    int d = imp->depth[u];
    if (d > maxd) maxd = d;
    if (trIn->left[u] >= 0) { imp->depth[trIn->left[u]] = d + 1; dq.push_back(trIn->left[u]); }
    if (trIn->right[u] >= 0) { imp->depth[trIn->right[u]] = d + 1; dq.push_back(trIn->right[u]); }
  }
  size_t perNodeSites = (size_t)ncat * ns;
  size_t needDown = (size_t)nn * perNodeSites * chunkNeed;
  (void)needDown;
  // decide chunk (only if not set yet)
  if (chunk == 0) {
    double bytesPerSitePerNode = (perNodeSites + 1) * sizeof(flt);
    double poolPerSite = (double)(maxd + 1) * (2 * perNodeSites + 2) * sizeof(flt);
    double budget = memBudgetBytes - std::min(memBudgetBytes * 0.5, poolPerSite * 1.3);
    if (budget < 64e6) budget = 64e6;
    chunk = (int)(budget / (bytesPerSitePerNode * (nn - 1) + poolPerSite));
    if (chunk > npat_) chunk = npat_;
    if (chunk < 16) chunk = 16;
  }
  nchunk = (npat + chunk - 1) / chunk;
  nodeStride = (int)((size_t)ncat * ns * chunk);
  size_t needDownSz = (size_t)nn * nodeStride;
  size_t needPool = (size_t)(maxd + 1) * (2 * (size_t)nodeStride + 2 * chunk);
  bool same = down.size() == needDownSz && nsc.size() == (size_t)nn * chunk;
  if (!same) {
    down.assign(needDownSz, 0);
    nsc.assign((size_t)nn * chunk, 0);
  }
  if (upPool.size() < needPool) upPool.assign(needPool, 0);
  for (int v = 0; v < trIn.n; v++) memset(&nsc[(size_t)v * chunk], 0, sizeof(flt) * chunk);
  int nthreads = omp_get_max_threads();
  if ((int)imp->th.size() != nthreads) {
    imp->th.resize(nthreads);
    imp->scr.resize(nthreads);
    for (int t = 0; t < nthreads; t++) {
      imp->th[t].init(nn, ns);
      imp->scr[t].init(ns, ncat, imp->BLK);
    }
  }
  accEdge.assign(nn, 0.0);
  accNni[0].assign(nn, 0.0); accNni[1].assign(nn, 0.0); accNni[2].assign(nn, 0.0);
  accBL[0].assign(nn, 0.0); accBL[1].assign(nn, 0.0); accBL[2].assign(nn, 0.0);
  haveEdge.assign(nn, 0);
  rootOff.assign(npat, 0.0);
  rootA.assign((size_t)npat * ncat, 0.0f);
  substCounts.assign((size_t)ns * ns, 0.0);
}

static void computeExp(const SubstModel& M, const GammaDiscrete& gam, double b, double e[4][20]) {
  for (int c = 0; c < 4; c++) {
    double rc = gam.rate[c];
    const double* lam = M.lam;
    for (int k = 0; k < M.ns; k++) {
      double x = lam[k] * b * rc;
      if (x < -700) x = -700;
      e[c][k] = exp(x);
    }
  }
}

// ---------- kernels (block-local, contiguous B) ----------
static void combRaw(Scratch& S, const SubstModel& M, const double e1[4][20],
                    const double e2[4][20], const flt* __restrict eg1, int ld1,
                    const flt* __restrict eg2, int ld2, int cat, int B) {
  const int ns = M.ns;
  flt* __restrict z1 = S.z1.data();
  flt* __restrict z2 = S.z2.data();
  for (int k = 0; k < ns; k++) {
    float a1 = (float)e1[cat][k], a2 = (float)e2[cat][k];
    const flt* __restrict g1 = eg1 + (size_t)k * ld1;
    const flt* __restrict g2 = eg2 + (size_t)k * ld2;
    for (int s = 0; s < B; s++) { z1[(size_t)k * B + s] = a1 * g1[s]; z2[(size_t)k * B + s] = a2 * g2[s]; }
  }
  flt* __restrict out = S.raw.data() + (size_t)cat * ns * B;
  const float(*U2)[20] = M.U2;
  for (int i = 0; i < ns; i++) {
    const float* __restrict Ui = U2[i];
    flt* __restrict o = out + (size_t)i * B;
    for (int s = 0; s < B; s++) o[s] = 0;
    for (int k = 0; k < ns; k++) {
      float u = Ui[k];
      const flt* __restrict q1 = z1 + (size_t)k * B;
      const flt* __restrict q2 = z2 + (size_t)k * B;
      for (int s = 0; s < B; s++) o[s] += u * (q1[s] * q2[s]);
    }
  }
}

static void applyRaw(Scratch& S, const SubstModel& M, const double e[4][20],
                     const flt* __restrict eg, int ld, int cat, int B, flt* __restrict out) {
  const int ns = M.ns;
  flt* __restrict z = S.z1.data();
  for (int k = 0; k < ns; k++) {
    float a = (float)e[cat][k];
    const flt* __restrict g = eg + (size_t)k * ld;
    for (int s = 0; s < B; s++) z[(size_t)k * B + s] = a * g[s];
  }
  const float(*U2)[20] = M.U2;
  for (int i = 0; i < ns; i++) {
    const float* __restrict Ui = U2[i];
    flt* __restrict o = out + (size_t)i * B;
    for (int s = 0; s < B; s++) o[s] = 0;
    for (int k = 0; k < ns; k++) {
      float u = Ui[k];
      const flt* __restrict q = z + (size_t)k * B;
      for (int s = 0; s < B; s++) o[s] += u * q[s];
    }
  }
}

static void fwdTransform(const SubstModel& M, const flt* __restrict rawIn, int B,
                         flt* __restrict dst, int ld) {
  const int ns = M.ns;
  const float(*W)[20] = M.W;
  for (int k = 0; k < ns; k++) {
    flt* __restrict o = dst + (size_t)k * ld;
    for (int s = 0; s < B; s++) o[s] = 0;
    for (int j = 0; j < ns; j++) {
      float w = W[j][k];
      const flt* __restrict q = rawIn + (size_t)j * B;
      for (int s = 0; s < B; s++) o[s] += w * q[s];
    }
  }
}

// normalize S.raw per site (over cats & states); writes scRow[s] = scInRow?/scalar + extra + ks
static void normalizeRaw(Scratch& S, const SubstModel& M, int B, flt* scRow,
                         const flt* scInRow, double scInScalar, double extra) {
  const int ns = M.ns, ncat = 4;
  flt* __restrict maxs = S.maxs.data();
  for (int s = 0; s < B; s++) maxs[s] = 0;
  for (int c = 0; c < ncat; c++) {
    const flt* r = S.raw.data() + (size_t)c * ns * B;
    for (int i = 0; i < ns; i++) {
      const flt* __restrict ri = r + (size_t)i * B;
      for (int s = 0; s < B; s++) { float v = fabsf_(ri[s]); if (v > maxs[s]) maxs[s] = v; }
    }
  }
  flt* __restrict scale = S.scale.data();
  int* __restrict ks = S.ks.data();
  for (int s = 0; s < B; s++) {
    float m = maxs[s];
    int e = 0;
    if (m > 0) { frexpf(m, &e); e -= 3; }
    ks[s] = e;
    scale[s] = fpow2(-e);
  }
  for (int c = 0; c < ncat; c++) {
    flt* r = S.raw.data() + (size_t)c * ns * B;
    for (int i = 0; i < ns; i++) {
      flt* __restrict ri = r + (size_t)i * B;
      for (int s = 0; s < B; s++) ri[s] *= scale[s];
    }
  }
  if (scRow) {
    for (int s = 0; s < B; s++) {
      double base = scInRow ? (double)scInRow[s] + scInScalar : scInScalar;
      scRow[s] = (flt)(base + extra + ks[s]);
    }
  }
}

// ---------- leaf fill ----------
void LikCore::fillLeaf(int leaf, int sOff, int nsites, const uint32_t* pmrow) {
  const int B = imp->BLK;
  const int nst = ns;
  flt* slot = down.data() + (size_t)leaf * nodeStride;
  (void)pmrow; (void)sOff;
  const uint32_t* row = alnPmask + (size_t)leaf * npat + sOff;
#pragma omp parallel
  {
    int tid = omp_get_thread_num();
    (void)tid;
#pragma omp for schedule(static)
    for (int s0 = 0; s0 < nsites; s0 += B) {
      int b = std::min(B, nsites - s0);
      for (int s = 0; s < b; s++) {
        uint32_t m = row[s0 + s];
        const std::vector<flt>* cache = nullptr;
        {
          // lock-free read attempt
          auto it = imp->leafCache.find(m);
          if (it != imp->leafCache.end()) cache = &it->second;
        }
        if (!cache) {
          std::vector<flt> v((size_t)nst * 4);
          for (int c = 0; c < 4; c++)
            for (int k = 0; k < nst; k++) {
              double acc = 0;
              for (int j = 0; j < nst; j++)
                if (m >> j & 1) acc += M.W[j][k];
              v[(size_t)c * nst + k] = (flt)acc;
            }
#pragma omp critical(leafcache)
          {
            auto res = imp->leafCache.emplace(m, std::move(v));
            cache = &res.first->second;
          }
        }
        const flt* v = cache->data();
        for (int c = 0; c < 4; c++) {
          flt* dst = slot + (size_t)c * nst * chunk + s0 + s;
          const flt* vc = v + (size_t)c * nst;
          for (int k = 0; k < nst; k++) dst[(size_t)k * chunk] = vc[k];
        }
      }
    }
  }
}

// ---------- down pass ----------
void LikCore::downPassRec(int u, int sOff, int nsites) {
  Tree& tr = *trp;
  const int B = imp->BLK;
  const int nst = ns;
  if (tr.left[u] < 0) {
    fillLeaf(u, sOff, nsites, nullptr);
    return;
  }
  int a = tr.left[u], b = tr.right[u];
  downPassRec(a, sOff, nsites);
  downPassRec(b, sOff, nsites);
  const flt* ga = down.data() + (size_t)a * nodeStride;
  const flt* gb = down.data() + (size_t)b * nodeStride;
  const flt* sca = &nsc[(size_t)a * chunk];
  const flt* scb = &nsc[(size_t)b * chunk];
  flt* gout = down.data() + (size_t)u * nodeStride;
  flt* scout = &nsc[(size_t)u * chunk];
  double eA[4][20], eB[4][20];
  computeExp(M, gam, tr.blen[a], eA);
  computeExp(M, gam, tr.blen[b], eB);
#pragma omp parallel
  {
    int tid = omp_get_thread_num();
    Scratch& S = imp->scr[tid];
    ThAcc& A = imp->th[tid];
    (void)A;
#pragma omp for schedule(static)
    for (int s0 = 0; s0 < nsites; s0 += B) {
      int bsz = std::min(B, nsites - s0);
      for (int c = 0; c < 4; c++)
        combRaw(S, M, eA, eB, ga + (size_t)c * nst * chunk + s0, chunk,
                gb + (size_t)c * nst * chunk + s0, chunk, c, bsz);
      normalizeRaw(S, M, bsz, nullptr, nullptr, 0.0, 0.0);
      for (int s = 0; s < bsz; s++)
        scout[s0 + s] = (flt)((double)sca[s0 + s] + (double)scb[s0 + s] + S.ks[s]);
      for (int c = 0; c < 4; c++)
        fwdTransform(M, S.raw.data() + (size_t)c * nst * bsz, bsz,
                     gout + (size_t)c * nst * chunk + s0, chunk);
    }
  }
}

// ---------- up-chain for one child ----------
// up2[c] = eig(comb(down[sib], up[u])) ; up[c] = eig(P(blen[c]) * up2raw)
void LikCore::upChain(int c, int sib, const flt* upe, const flt* scuRow, bool hasUp,
                      int sOff, int nsites, flt* up2e, flt* sc2row, flt* ucpe, flt* scuCrow) {
  Tree& tr = *trp;
  const int B = imp->BLK;
  const int nst = ns;
  const flt* gsib = down.data() + (size_t)sib * nodeStride;
  const flt* scsib = &nsc[(size_t)sib * chunk];
  double eS[4][20], eC[4][20];
  computeExp(M, gam, tr.blen[sib], eS);
  computeExp(M, gam, tr.blen[c], eC);
  double e0[4][20];
  for (int c2 = 0; c2 < 4; c2++)
    for (int k = 0; k < ns; k++) e0[c2][k] = 1.0;
#pragma omp parallel
  {
    int tid = omp_get_thread_num();
    Scratch& S = imp->scr[tid];
#pragma omp for schedule(static)
    for (int s0 = 0; s0 < nsites; s0 += B) {
      int bsz = std::min(B, nsites - s0);
      // ---- up2[c] ----
      for (int cc = 0; cc < 4; cc++) {
        if (hasUp)
          combRaw(S, M, eS, e0, gsib + (size_t)cc * nst * chunk + s0, chunk,
                  upe + (size_t)cc * nst * chunk + s0, chunk, cc, bsz);
        else
          applyRaw(S, M, eS, gsib + (size_t)cc * nst * chunk + s0, chunk, cc, bsz,
                   S.raw.data() + (size_t)cc * nst * bsz);
      }
      normalizeRaw(S, M, bsz, sc2row + s0, scsib + s0, scuRow ? (double)scuRow[s0] : 0.0, 0.0);
      // note: normalizeRaw uses scInRow + scalar; for hasUp we need scsib[s] + scu[s];
      // handled by passing scInRow=scsib and scalar=scuRow[s0]?? -- scu varies per site; fix below
      for (int s = 0; s < bsz; s++)
        sc2row[s0 + s] = (flt)((double)scsib[s0 + s] +
                               (scuRow ? (double)scuRow[s0 + s] : 0.0) + S.ks[s]);
      // ---- up[c] ----
      for (int cc = 0; cc < 4; cc++) {
        applyRaw(S, M, eC, up2e + (size_t)cc * nst * chunk + s0, chunk, cc, bsz,
                 S.T1.data() + (size_t)cc * nst * bsz);
      }
      // normalize T1 into eigen domain
      // reuse normalizeRaw on a raw laid out as ncat*ns*B: T1 is ns*B per cat...
      // copy approach: transform per cat after per-cat normalization is wrong (scale must be per site over cats)
      // -> assemble cats into S.raw, normalize, then fwdTransform
      for (int cc = 0; cc < 4; cc++)
        memcpy(S.raw.data() + (size_t)cc * nst * bsz, S.T1.data() + (size_t)cc * nst * bsz,
               sizeof(flt) * (size_t)nst * bsz);
      normalizeRaw(S, M, bsz, nullptr, nullptr, 0.0, 0.0);
      for (int s = 0; s < bsz; s++)
        scuCrow[s0 + s] = (flt)((double)sc2row[s0 + s] + S.ks[s]);
      for (int cc = 0; cc < 4; cc++)
        fwdTransform(M, S.raw.data() + (size_t)cc * nst * bsz, bsz,
                     ucpe + (size_t)cc * nst * chunk + s0, chunk);
    }
  }
}
