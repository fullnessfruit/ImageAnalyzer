#pragma once
#include "node-api.hpp"

// Recognition lattices are time-major, with the CTC blank at class zero.
struct Lattice {
  F32 data;
  unsigned T, C;
  Lattice(E e, V v)
      : data(e, get(e, v, "data")), T(integer(e, get(e, v, "T"))),
        C(integer(e, get(e, v, "C"))) {
    if (!C || static_cast<size_t>(T) * C > data.n)
      throw std::runtime_error("Truncated OCR lattice");
  }
  const float *row(unsigned i) const {
    return data.p + static_cast<size_t>(i) * C;
  }
};
V greedy(E e, Args args) {
  Lattice lat(e, args[0]);
  V result = array(e, 0);
  unsigned prev = 0, i = 0;
  for (unsigned t = 0; t < lat.T; t++) {
    auto row = lat.row(t);
    float high = 0;
    unsigned index = 0;
    for (unsigned c = 0; c < lat.C; c++)
      if (row[c] > high) {
        high = row[c];
        index = c;
      }
    if (index && index != prev)
      set(e, result, i++, num(e, index));
    prev = index;
  }
  return result;
}
V ctc(E e, Args args) {
  Lattice lat(e, args[0]);
  auto classes = args[1];
  unsigned n = len(e, classes);
  if (n > 65536)
    throw std::runtime_error("OCR keyword too long");
  constexpr double low = -1e30;
  auto add = [](double a, double b) {
    if (a == low)
      return b;
    if (b == low)
      return a;
    return std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
  };
  const size_t count = 2 * n + 1;
  std::vector<std::vector<unsigned>> ids(count, {0});
  for (unsigned i = 0; i < n; i++) {
    V group = at(e, classes, i);
    auto &target = ids[2 * i + 1];
    target.clear();
    for (unsigned j = 0; j < len(e, group); j++)
      target.push_back(integer(e, at(e, group, j), lat.C - 1));
    if (target.empty())
      throw std::runtime_error("Missing OCR class");
  }
  // State 0 stays live, allowing any prefix. Compare positions before and
  // after a trailing blank so suffixes do not penalize a keyword.
  std::vector<double> alpha(count, low), next(count);
  alpha[0] = 0;
  double best = low;
  int end = -1;
  for (unsigned t = 0; n && t < lat.T; t++) {
    auto row = lat.row(t);
    next[0] = 0;
    for (size_t i = 1; i < count; i++) {
      double acc = add(alpha[i], alpha[i - 1]);
      if (i >= 2 && ids[i][0] && ids[i][0] != ids[i - 2][0])
        acc = add(acc, alpha[i - 2]);
      if (acc == low) {
        next[i] = low;
        continue;
      }
      double p = 1e-12;
      for (auto k : ids[i])
        p = std::max(p, double(row[k]));
      next[i] = acc + std::log(p);
    }
    alpha.swap(next);
    double score = std::max(alpha[count - 2], alpha.back());
    if (score > best) {
      best = score;
      end = t;
    }
  }
  auto result = object(e);
  put(e, result, "score", num(e, end < 0 ? 0 : std::exp(best / n)));
  put(e, result, "endStep", num(e, end));
  return result;
}

double similarity(F32 a, F32 b) {
  if (a.n != b.n)
    return 0;
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.n; i++) {
    double x = a.p[i], y = b.p[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  double denominator = std::sqrt(na) * std::sqrt(nb);
  return denominator > 0 ? dot / denominator : 0;
}
double galleryScore(E e, F32 query, V entry, bool hybrid) {
  auto samples = get(e, entry, "vectors");
  double high = -1;
  for (unsigned i = 0; i < len(e, samples); i++)
    high = std::max(high, similarity(query, F32(e, at(e, samples, i))));
  return hybrid
             ? (similarity(query, F32(e, get(e, entry, "centroid"))) + high) / 2
             : high;
}
V rankGallery(E e, Args a) {
  F32 q(e, a[0]);
  bool hybrid = stringOf(e, a[2]) == "hybrid";
  double best = -1, second = -1;
  int index = -1;
  for (unsigned i = 0; i < len(e, a[1]); i++) {
    double s = galleryScore(e, q, at(e, a[1], i), hybrid);
    if (s > best) {
      second = best;
      best = s;
      index = i;
    } else if (s > second)
      second = s;
  }
  V result = object(e);
  put(e, result, "score", num(e, best));
  put(e, result, "index", num(e, index));
  put(e, result, "runnerUp", num(e, std::max(0., second)));
  return result;
}
V cosine(E e, Args a) { return num(e, similarity(F32(e, a[0]), F32(e, a[1]))); }
V score(E e, Args a) {
  return num(
      e, galleryScore(e, F32(e, a[0]), a[1], stringOf(e, a[2]) == "hybrid"));
}
V normalize(E e, Args a) {
  F32 x(e, a[0]);
  double sum = 0;
  for (size_t i = 0; i < x.n; i++)
    sum += double(x.p[i]) * x.p[i];
  sum = sum > 0 ? std::sqrt(sum) : 1;
  std::vector<float> v(x.n);
  for (size_t i = 0; i < x.n; i++)
    v[i] = float(x.p[i] / sum);
  return floats(e, v.data(), x.n);
}

// Convert packed RGB into model inputs. Strided writes support padded OCR
// batches without allocating or copying a tensor for each text strip.
V pixels(E e, Args a) {
  Bytes src(e, a[0]);
  F32 dst(e, a[1]);
  size_t w = integer(e, a[2]), h = integer(e, a[3]), stride = integer(e, a[4]),
         offset = integer(e, a[5]);
  unsigned flags = integer(e, a[6], 15);
  double scale = number(e, a[7]), mean[3], sigma[3];
  const size_t plane = stride * h;
  if (!w || !h || stride < w || src.n < w * h * 3 || offset + plane * 3 > dst.n)
    throw std::runtime_error("Image stride or length mismatch");
  for (unsigned c = 0; c < 3; c++) {
    mean[c] = number(e, at(e, a[8], c));
    sigma[c] = number(e, at(e, a[9], c));
    if (!sigma[c])
      throw std::runtime_error("Zero deviation");
  }
  for (size_t y = 0; y < h; y++)
    for (size_t x = 0; x < w; x++) {
      auto source = src.p + 3 * (y * w + ((flags & 1) ? w - 1 - x : x));
      for (size_t c = 0; c < 3; c++) {
        double raw = source[(flags & 2) ? 2 - c : c];
        auto index =
            (flags & 4) ? 3 * (y * stride + x) + c : c * plane + y * stride + x;
        double scaled = (flags & 8) ? raw / 255. : raw * scale;
        dst.p[offset + index] = float((scaled - mean[c]) / sigma[c]);
      }
    }
  return none(e);
}
void addVision(E e, V exports) {
  expose<1, greedy>(e, exports, "greedy");
  expose<2, ctc>(e, exports, "ctc");
  expose<2, cosine>(e, exports, "cosine");
  expose<3, score>(e, exports, "score");
  expose<3, rankGallery>(e, exports, "rank");
  expose<1, normalize>(e, exports, "normalize");
  expose<10, pixels>(e, exports, "pixels");
}
