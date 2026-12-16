#include "phylo.h"

// ---------- regularized incomplete gamma ----------
static double gser(double a, double x) {
  if (x <= 0) return 0;
  double ap = a, sum = 1.0 / a, del = sum;
  for (int i = 0; i < 500; i++) {
    ap += 1;
    del *= x / ap;
    sum += del;
    if (fabs(del) < fabs(sum) * 1e-14) break;
  }
  return sum * exp(-x + a * log(x) - lgamma(a));
}
static double gcf(double a, double x) {
  int itmax = 500;
  double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (int i = 1; i <= itmax; i++) {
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
  // inverse of gammp for 0<p<1
  if (p <= 0) return 0;
  if (p >= 1) return 1e30;
  double x = a;  // initial guess near the mean
  for (int it = 0; it < 200; it++) {
    double f = gammp(a, x) - p;
    if (fabs(f) < 1e-13) break;
    double g = exp(-x + a * log(x) - lgamma(a));  // pdf
    double dx = f / g;
    double xnew = x - dx;
    if (!(xnew > 0)) xnew = x / 2;
    double step = fabs(xnew - x);
    x = xnew;
    if (step < 1e-12 * (1 + fabs(x))) break;
  }
  return x;
}

void GammaDiscrete::set(double a) {
  alpha = a;
  double y[5];
  y[0] = 0;
  for (int k = 1; k <= 3; k++) y[k] = igami(a, k / 4.0);
  y[4] = 1e30;
  w[k] no;
}
