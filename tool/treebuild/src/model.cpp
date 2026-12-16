#include "phylo.h"

// ---------- regularized incomplete gamma ----------
static double gser(double a, double x) {
  if (x <= 0) return 0;
  double ap = a, sum = 1.0 / a, del = sum;
  for (int i = 0; i < 1000; i++) {
    ap += 1;
    del *= x / ap;
    sum += del;
    if (fabs(del) < fabs(sum) * 1e-15) break;
  }
  return sum * exp(-x + a * log(x) - lgamma(a));
}
static double gcf(double a, double x) {
  double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (int i = 1; i <= 1000; i++) {
    double an = -i * (i - a);
    b += 2;
    d = an * d + b; if (fabs(d) < 1e-300) d = 1e-300;
    c = b + an / c; if (fabs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    double del = d * c;
    h *= del;
    if (fabs(del - 1) < 1e-14) break;
  }
  return exp(-x + a * log(x) - lgamma(a)) * h;
}
static double gammp(double a, double x) {
  if (x <= 0) return 0;
  if (x < a + 1) return gser(a, x);
  return 1 - gcf(a, x);
}
static double igami(double a, double p) {
  if (p <= 0) return 0;
  if (p >= 1) return 1e30;
  double x = a * 0.7 + 0.5;
  double lo = 1e-30, hi = 1e30;
  for (int it = 0; it < 300; it++) {
    double f = gammp(a, x) - p;
    if (f > 0) hi = x; else lo = x;
    double g = exp(-x + a * log(x) - lgamma(a));
    double dx = (fabs(g) > 0) ? f / g : 0;
    double xnew = x - dx;
    if (!(xnew > lo) || !(xnew < hi)) xnew = 0.5 * (lo + hi);
    if (fabs(xnew - x) < 1e-13 * (1 + fabs(x))) { x = xnew; break; }
    x = xnew;
  }
  return x;
}

void GammaDiscrete::set(double a) {
  if (a < 0.02) a = 0.02;
  if (a > 500) a = 500;
  alpha = a;
  double y[5];
  y[0] = 0;
  for (int k = 1; k <= 3; k++) y[k] = igami(a, k / 4.0);
  // quartile means for gamma(shape a, scale 1/a):
  // E over quartile = 1 - 4*(y2^a e^{-y2} - y1^a e^{-y1})/(a*Gamma(a))  (in y = a*x units)
  double lga = lgamma(a);
  for (int k = 0; k < 4; k++) {
    double y1 = y[k], y2 = y[k + 1];
    double t1 = (y1 > 700) ? 0 : pow(y1, a) * exp(-y1);
    double t2 = (y2 > 700) ? 0 : pow(y2, a) * exp(-y2);
    double m = 1.0 - 4.0 * (t2 - t1) / (a * exp(lga));
    rate[k] = m;
    w[k] = 0.25;
  }
  double s = 0;
  for (int k = 0; k < 4; k++) s += w[k] * rate[k];
  if (s > 0) for (int k = 0; k < 4; k++) rate[k] /= s;
}

// ---------- symmetric Jacobi eigenvalue ----------
// A: ns x ns symmetric (row-major ns x ns), output eval[k], U column k = eigenvector
static void jacobi_eig(int ns, double* A, double* eval, double* U) {
  const int MAX = 20;
  double a[MAX][MAX], v[MAX][MAX];
  for (int i = 0; i < ns; i++)
    for (int j = 0; j < ns; j++) { a[i][j] = A[i * ns + j]; v[i][j] = (i == j) ? 1.0 : 0.0; }
  for (int sweep = 0; sweep < 100; sweep++) {
    double off = 0;
    for (int i = 0; i < ns; i++)
      for (int j = i + 1; j < ns; j++) off += a[i][j] * a[i][j];
    if (off < 1e-26) break;
    for (int p = 0; p < ns - 1; p++)
      for (int q = p + 1; q < ns; q++) {
        if (fabs(a[p][q]) < 1e-300) continue;
        double theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1));
        double c = 1 / sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < ns; k++) {
          double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < ns; k++) {
          double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < ns; k++) {
          double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
  }
  for (int k = 0; k < ns; k++) eval[k] = a[k][k];
  for (int i = 0; i < ns; i++)
    for (int k = 0; k < ns; k++) U[i * ns + k] = v[i][k];
}

void SubstModel::setEqualPi() {
  for (int i = 0; i < ns; i++) pi[i] = 1.0 / ns;
}
void SubstModel::setPiFromCounts(const double* cnt, double pseudo) {
  double tot = 0;
  for (int i = 0; i < ns; i++) { pi[i] = cnt[i] + pseudo; tot += pi[i]; }
  for (int i = 0; i < ns; i++) pi[i] /= tot;
  for (int i = 0; i < ns; i++) if (pi[i] < 1e-4) pi[i] = 1e-4;
  double s = 0; for (int i = 0; i < ns; i++) s += pi[i];
  for (int i = 0; i < ns; i++) pi[i] /= s;
}
void SubstModel::setPoissonSigma() {
  for (int i = 0; i < ns; i++)
    for (int j = 0; j < ns; j++) sig[i][j] = (i == j) ? 0 : 1;
}
void SubstModel::setGTRfrom6(const double r6[6]) {
  // order: AC AG AT CG CT GT ; CT fixed to 1
  int idx[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
  for (auto& e : idx) { sig[e[0]][e[1]] = 0; sig[e[1]][e[0]] = 0; }
  for (int k = 0; k < 6; k++) {
    double r = (k == 4) ? 1.0 : r6[k];
    if (r < 1e-4) r = 1e-4;
    if (r > 1e4) r = 1e4;
    sig[idx[k][0]][idx[k][1]] = r;
    sig[idx[k][1]][idx[k][0]] = r;
  }
}
void SubstModel::setSigmaFromCounts(const double* C, double pseudo) {
  for (int i = 0; i < ns; i++)
    for (int j = 0; j < ns; j++) sig[i][j] = 0;
  for (int i = 0; i < ns; i++)
    for (int j = i + 1; j < ns; j++) {
      double c = C[i * ns + j] + C[j * ns + i] + pseudo;
      double denom = pi[i] * pi[j];
      double s = c / (denom > 0 ? denom : 1e-12);
      if (s > 1e6) s = 1e6;
      sig[i][j] = sig[j][i] = s;
    }
}

void SubstModel::finalize() {
  // normalize so expected rate = 1: rate = 2 * sum_{i<j} sig_ij pi_i pi_j
  double r = 0;
  for (int i = 0; i < ns; i++)
    for (int j = i + 1; j < ns; j++) r += sig[i][j] * pi[i] * pi[j];
  r *= 2;
  if (r <= 0) { setPoissonSigma(); r = 0; for (int i = 0; i < ns; i++) for (int j = i+1; j < ns; j++) r += sig[i][j]*pi[i]*pi[j]; r *= 2; }
  double scale = 1.0 / r;
  // symmetric form S = D Q D^{-1} has entries sig_ij sqrt(pi_i pi_j); eigenvalues scale with sqrt? No:
  // Q = D^{-1} S D, so S has same eigenvalues as Q. Normalize sig by 'scale' -> lam scaled by 'scale'.
  double S[20][20];
  for (int i = 0; i < ns; i++)
    for (int j = 0; j < ns; j++)
      S[i][j] = (i == j) ? 0 : sig[i][j] * sqrt(pi[i] * pi[j]) * scale;
  // For diagonal we need S_ii = Q_ii = -sum_j sig_ij pi_j * scale  (S_ii = Q_ii since D cancels on diag)
  for (int i = 0; i < ns; i++) {
    double qd = 0;
    for (int j = 0; j < ns; j++) if (j != i) qd += sig[i][j] * pi[j];
    S[i][i] = -qd * scale;
  }
  double Amat[400], U[400], eval[20];
  for (int i = 0; i < ns; i++)
    for (int j = 0; j < ns; j++) Amat[i * ns + j] = S[i][j];
  jacobi_eig(ns, Amat, eval, U);
  for (int k = 0; k < ns; k++) lam[k] = eval[k];
  for (int i = 0; i < ns; i++)
    for (int k = 0; k < ns; k++) {
      W[i][k] = U[i * ns + k] * sqrt(pi[i]);
      U2[i][k] = U[i * ns + k] / sqrt(pi[i]);
    }
}
