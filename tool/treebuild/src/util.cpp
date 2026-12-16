#include "phylo.h"

double now_sec() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

// ---------- fasta ----------
static uint32_t dna_mask(char c) {
  switch (c) {
    case 'A': case 'a': return 1u << 0;
    case 'C': case 'c': return 1u << 1;
    case 'G': case 'g': return 1u << 2;
    case 'T': case 't': case 'U': case 'u': return 1u << 3;
    case 'R': case 'r': return (1u << 0) | (1u << 2);
    case 'Y': case 'y': return (1u << 1) | (1u << 3);
    case 'S': case 's': return (1u << 1) | (1u << 2);
    case 'W': case 'w': return (1u << 0) | (1u << 3);
    case 'K': case 'k': return (1u << 2) | (1u << 3);
    case 'M': case 'm': return (1u << 0) | (1u << 1);
    case 'B': case 'b': return (1u << 1) | (1u << 2) | (1u << 3);
    case 'D': case 'd': return (1u << 0) | (1u << 2) | (1u << 3);
    case 'H': case 'h': return (1u << 0) | (1u << 1) | (1u << 3);
    case 'V': case 'v': return (1u << 0) | (1u << 1) | (1u << 2);
    default: return 0xFu;   // N, -, ?, X, digits, other -> missing (all states)
  }
}
static uint32_t aa_mask(char c) {
  static const char* order = "ARNDCQEGHILKMFPSTWYV";
  if (c >= 'a' && c <= 'z') c = c - 32;
  const char* p = strchr(order, c);
  if (p) return 1u << (p - order);
  if (c == 'B') return (1u << 2) | (1u << 3);   // N,D
  if (c == 'Z') return (1u << 5) | (1u << 6);   // Q,E
  if (c == 'J') return (1u << 9) | (1u << 10);  // I,L
  if (c == 'U') return 1u << 4;                 // C
  if (c == 'O') return 1u << 8;                 // L (pyl -> approximate)
  return (1u << 20) - 1;                        // X,-,?,* -> missing (all states)
}

bool load_alignment(const char* path, Alignment& al, std::string& err) {
  FILE* f = fopen(path, "rb");
  if (!f) { err = "cannot open "; err += path; return false; }
  std::vector<std::string> names, seqs;
  std::string line;
  line.reserve(1 << 16);
  int c;
  bool haveName = false;
  std::string name, cur;
  // fast line reader
  std::vector<char> lbuf;
  lbuf.reserve(1 << 20);
  while (true) {
    lbuf.clear();
    while ((c = fgetc(f)) != EOF && c != '\n') lbuf.push_back((char)c);
    if (lbuf.empty() && c == EOF) break;
    if (!lbuf.empty() && lbuf.back() == '\r') lbuf.pop_back();
    line.assign(lbuf.begin(), lbuf.end());
    if (!line.empty() && line[0] == '>') {
      if (haveName) { names.push_back(name); seqs.push_back(cur); }
      name.clear(); cur.clear();
      for (size_t i = 1; i < line.size(); i++)
        if (line[i] != ' ' && line[i] != '\t') name += line[i];
      haveName = true;
    } else if (haveName) {
      for (size_t i = 0; i < line.size(); i++) {
        char ch = line[i];
        if (ch == ' ' || ch == '\t' || ch == '\r') continue;
        cur += ch;
      }
    }
    if (c == EOF) break;
  }
  if (haveName) { names.push_back(name); seqs.push_back(cur); }
  fclose(f);
  if (names.empty()) { err = "no sequences"; return false; }
  al.n = (int)names.size();
  al.ncol = (int)seqs[0].size();
  for (auto& s : seqs)
    if ((int)s.size() != al.ncol) { err = "sequences have different lengths"; return false; }
  if (al.ncol < 1) { err = "empty alignment"; return false; }
  // alphabet detection on a sample
  size_t dn = 0, tot = 0;
  int step = std::max(1, al.n / 200);
  for (int i = 0; i < al.n; i += 1)
    for (int j = 0; j < al.ncol; j += 3) {
      char ch = seqs[i][j];
      if (ch == '-' || ch == '?' || ch == '.' || ch == 'N' || ch == 'n' ||
          ch == 'X' || ch == 'x' || ch == 'O' || ch == 'o') continue;
      tot++;
      if (ch == 'A' || ch == 'a' || ch == 'C' || ch == 'c' || ch == 'G' || ch == 'g' ||
          ch == 'T' || ch == 't' || ch == 'U' || ch == 'u') dn++;
    }
  al.isDNA = (tot == 0) || (dn >= 0.9 * tot);
  al.nstate = al.isDNA ? 4 : 20;
  al.names.swap(names);
  al.mask.assign((size_t)al.n * al.ncol, 0);
  for (int i = 0; i < al.n; i++) {
    uint32_t* row = &al.mask[(size_t)i * al.ncol];
    const std::string& s = seqs[i];
    if (al.isDNA)
      for (int j = 0; j < al.ncol; j++) row[j] = dna_mask(s[j]);
    else
      for (int j = 0; j < al.ncol; j++) row[j] = aa_mask(s[j]);
  }
  // ---- pattern compression ----
  size_t nc = al.ncol;
  std::vector<uint64_t> h(nc);
  const uint32_t* base = al.mask.data();
  for (size_t j = 0; j < nc; j++) {
    uint64_t hh = 1469598103934665603ULL;
    for (int i = 0; i < al.n; i++) {
      uint32_t m = base[(size_t)i * nc + j];
      hh ^= m; hh *= 1099511628211ULL;
      hh = (hh >> 29) | (hh << 35);
    }
    h[j] = hh;
  }
  std::vector<int> order(nc);
  for (size_t j = 0; j < nc; j++) order[j] = (int)j;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return h[a] < h[b]; });
  std::vector<int> rep(nc, -1);
  std::vector<double> wmap(nc, 0.0);
  size_t a = 0;
  while (a < nc) {
    size_t b = a;
    while (b < nc && h[order[b]] == h[order[a]]) b++;
    int firstRep = -1;
    for (size_t x = a; x < b; x++) {
      int col = order[x];
      if (firstRep < 0) { firstRep = col; wmap[col] = 1; rep[col] = col; continue; }
      bool same = true;
      for (int i = 0; i < al.n; i++)
        if (base[(size_t)i * nc + col] != base[(size_t)i * nc + firstRep]) { same = false; break; }
      if (same) { wmap[firstRep] += 1; rep[col] = firstRep; }
      else { wmap[col] = 1; rep[col] = col; firstRep = col; }
    }
    a = b;
  }
  al.pat.clear(); al.patw.clear();
  for (size_t j = 0; j < nc; j++)
    if (rep[j] == (int)j) { al.pat.push_back((int)j); al.patw.push_back(wmap[j]); }
  al.npat = (int)al.pat.size();
  al.totalW = 0;
  for (double w : al.patw) al.totalW += w;
  // compact pattern-major mask array
  al.pmask.assign((size_t)al.n * al.npat, 0);
  for (int i = 0; i < al.n; i++) {
    const uint32_t* row = &base[(size_t)i * nc];
    uint32_t* dst = &al.pmask[(size_t)i * al.npat];
    for (int p = 0; p < al.npat; p++) dst[p] = row[al.pat[p]];
  }
  std::vector<uint32_t>().swap(al.mask);  // free raw columns
  return true;
}
