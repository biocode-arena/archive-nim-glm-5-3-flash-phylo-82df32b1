#pragma once
#include <vector>
#include <string>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <algorithm>
#include <omp.h>

typedef float flt;

// ---------------- alignment ----------------
struct Alignment {
  int n = 0;          // taxa
  int ncol = 0;       // original columns
  int nstate = 4;     // 4 DNA / 20 protein
  bool isDNA = true;
  std::vector<std::string> names;
  std::vector<uint32_t> mask;  // n * ncol (temporary), bitmask over states
  std::vector<uint32_t> pmask; // n * npat, mask per pattern (compact)
  // pattern compression
  int npat = 0;
  std::vector<int> pat;      // representative column per pattern
  std::vector<double> patw;  // weight (number of collapsed columns)
  double totalW = 0;
};

// read fasta, encode masks, detect alphabet, compress patterns
bool load_alignment(const char* path, Alignment& al, std::string& err);

// ---------------- substitution model ----------------
struct SubstModel {
  int ns = 4;
  double pi[20];
  double sig[20][20];   // exchangeabilities (symmetric, diag 0, unnormalized)
  // derived after finalize():
  double lam[20];
  double W[20][20];     // W[j][k] = U[j][k]*sqrt(pi[j])
  double U2[20][20];    // U2[i][k] = U[i][k]/sqrt(pi[i])

  SubstModel() { memset(this, 0, sizeof(*this)); }
  void setEqualPi();                    // pi = 1/ns
  void setPiFromCounts(const double* cnt, double pseudo = 1.0);
  void setPoissonSigma();
  void setGTRfrom6(const double r6[6]); // AC AG AT CG CT GT (CT fixed 1)
  void setSigmaFromCounts(const double* C, double pseudo); // C: ns x ns symmetric-ish counts
  void finalize();                      // eigen decomposition, rate normalization to 1
};

// discrete gamma (4 categories, equal weights, mean 1)
struct GammaDiscrete {
  double alpha = 1.0;
  double rate[4], w[4];
  void set(double a);
};

// ---------------- tree ----------------
struct Tree {
  int n = 0, nn = 0, root = 0;
  std::vector<int> parent, left, right;
  std::vector<double> blen;  // blen[v]: edge (v, parent[v])
  void initLeaves(int ntaxa); // allocate leaf nodes only
  int newNode(int a, int b, double la, double lb); // create internal, returns id
  int depthMax() const;
  bool sanity(std::string& err) const;
};

// distance matrix + NJ
struct DistMat {
  int n = 0;
  std::vector<float> d; // packed lower triangle, idx(i,j) for i>j
  float& at(int i, int j) { return i > j ? d[(size_t)i * (i - 1) / 2 + j] : d[(size_t)j * (j - 1) / 2 + i]; }
  const float& at(int i, int j) const { return i > j ? d[(size_t)i * (i - 1) / 2 + j] : d[(size_t)j * (j - 1) / 2 + i]; }
};

void compute_distances(const Alignment& al, DistMat& dm);
bool nj_tree(const DistMat& dm, Tree& tr, std::string& err); // full O(n^3) for small n
bool nj_tree_tophits(const DistMat& dm, Tree& tr, std::string& err); // for large n

// ---------------- likelihood core ----------------
struct LikCore {
  Alignment& al;
  Tree& tr;
  SubstModel& M;
  GammaDiscrete& gam;
  int ns, ncat = 4;
  // chunked buffers
  int chunk = 0, nchunk = 0, curChunk = 0, curN = 0;
  std::vector<flt> down;    // [node][cat][k][site]
  std::vector<flt> nsc;     // [node][site]  scale: true = stored * 2^sc
  std::vector<flt> upPool;  // [depth][cat][k][site]
  int nodeStride = 0;
  size_t maxDepth = 0;
  std::vector<std::vector<flt> > scr; // per-thread scratch

  // accumulators (reduced across threads after each sweep)
  double logL = 0;
  std::vector<double> accEdge;       // [nn] edge logL for edge (v,parent)
  std::vector<double> accNni[3];     // [nn] candidate topology logL (0=current,1,2)
  std::vector<uint8_t> haveEdge;     // [nn]
  // root A arrays for alpha optimization
  std::vector<double> rootOff;       // [npat] ln-domain offset
  std::vector<flt> rootA;            // [npat*ncat]
  // ancestral substitution counts
  std::vector<double> substCounts;   // [ns*ns]

  // config
  double blMin = 1e-5, blMax = 9.0;

  void configure(const Tree& tr, int npat, double memBudgetBytes);
  // mode flags per sweep
  struct SweepCfg {
    bool edgeLL = true;   // accumulate per-edge logL (accEdge)
    bool rootA = false;   // accumulate root A arrays
    bool nni = false;     // evaluate 3 topologies around internal edges
    bool blStencil = false; // evaluate 3-point logL stencil per edge
    bool counts = false;  // ancestral reconstruction counts
  };
  double sweep(const SweepCfg& cfg); // returns total weighted logL

  double fullLogL(); // LIKE-only sweep
};

// ---------------- newick io ----------------
std::string to_newick(const Tree& tr, const Alignment& al);
bool write_tree_atomic(const char* path, const std::string& s, std::string& err);

// ---------------- misc ----------------
double now_sec();
