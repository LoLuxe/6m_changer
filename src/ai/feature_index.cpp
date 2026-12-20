#include "ai/feature_index.h"
#include "config/app_config.h"

#include <fstream>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace mv {

static float half_to_float(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            f = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | (0xFFu << 23) | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

void FeatureIndex::clear() {
    dim_ = 0;
    n_clusters_ = 0;
    total_vectors_ = 0;
    centroids_.clear();
    offsets_.clear();
    sizes_.clear();
    vectors_.clear();
}

bool FeatureIndex::load(const std::string& path, std::string& err_out) {
    clear();
    std::ifstream f(std::filesystem::path(wide_from_utf8(path)), std::ios::binary);
    if (!f.is_open()) {
        err_out = "Не удалось открыть файл индекса: " + path;
        return false;
    }

    char magic[4]{};
    f.read(magic, 4);
    if (std::memcmp(magic, "VIDX", 4) != 0) {
        err_out = "Неверный формат .vidx";
        return false;
    }

    uint32_t version = 0, dim = 0, n_clusters = 0, total = 0, nprobe = 8;
    f.read(reinterpret_cast<char*>(&version), 4);
    f.read(reinterpret_cast<char*>(&dim), 4);
    f.read(reinterpret_cast<char*>(&n_clusters), 4);
    f.read(reinterpret_cast<char*>(&total), 4);
    f.read(reinterpret_cast<char*>(&nprobe), 4);

    if (version != 1 || dim == 0 || dim > 4096 || n_clusters == 0 || total == 0 || total > 250000) {
        err_out = "Некорректный заголовок .vidx";
        return false;
    }

    centroids_.resize(static_cast<size_t>(n_clusters) * dim);
    f.read(reinterpret_cast<char*>(centroids_.data()), static_cast<std::streamsize>(centroids_.size() * sizeof(float)));

    sizes_.resize(n_clusters);
    f.read(reinterpret_cast<char*>(sizes_.data()), static_cast<std::streamsize>(n_clusters * sizeof(uint32_t)));

    offsets_.resize(n_clusters);
    uint32_t cur = 0;
    for (uint32_t c = 0; c < n_clusters; ++c) {
        offsets_[c] = cur;
        cur += sizes_[c];
    }
    if (cur != total) {
        clear();
        err_out = "Повреждённый индекс .vidx (размер кластеров не совпадает)";
        return false;
    }

    std::vector<uint16_t> fp16(static_cast<size_t>(total) * dim);
    f.read(reinterpret_cast<char*>(fp16.data()), static_cast<std::streamsize>(fp16.size() * sizeof(uint16_t)));
    if (!f) {
        clear();
        err_out = "Неполное чтение файла .vidx";
        return false;
    }

    vectors_.resize(fp16.size());
    for (size_t i = 0; i < fp16.size(); ++i) {
        vectors_[i] = half_to_float(fp16[i]);
    }

    dim_ = dim;
    n_clusters_ = n_clusters;
    total_vectors_ = total;
    default_nprobe_ = std::clamp<uint32_t>(nprobe, 1, n_clusters_);
    return true;
}

static inline float l2_sq(const float* a, const float* b, uint32_t dim) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        float d0 = a[i] - b[i];
        float d1 = a[i + 1] - b[i + 1];
        float d2 = a[i + 2] - b[i + 2];
        float d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

void FeatureIndex::apply(
    const float* in_features,
    int n_frames,
    float index_rate,
    float* out_features,
    int nprobe,
    int top_k
) const {
    const size_t total_elems = static_cast<size_t>(n_frames) * dim_;
    if (!is_loaded() || index_rate <= 0.001f || n_frames <= 0) {
        if (out_features != in_features) {
            std::memcpy(out_features, in_features, total_elems * sizeof(float));
        }
        return;
    }

    const int np = std::clamp(nprobe > 0 ? nprobe : static_cast<int>(default_nprobe_), 1, static_cast<int>(n_clusters_));
    const int k = std::clamp(top_k, 1, 16);
    const float inv_rate = 1.0f - index_rate;

    std::vector<std::pair<float, uint32_t>> cluster_dists(n_clusters_);
    std::vector<std::pair<float, uint32_t>> best_k;
    best_k.reserve(static_cast<size_t>(k) + 1);
    std::vector<float> accum(dim_, 0.0f);

    for (int t = 0; t < n_frames; ++t) {
        const float* q = in_features + static_cast<size_t>(t) * dim_;
        float* dst = out_features + static_cast<size_t>(t) * dim_;

        for (uint32_t c = 0; c < n_clusters_; ++c) {
            const float* cent = centroids_.data() + static_cast<size_t>(c) * dim_;
            cluster_dists[c] = {l2_sq(q, cent, dim_), c};
        }
        std::partial_sort(
            cluster_dists.begin(),
            cluster_dists.begin() + np,
            cluster_dists.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; }
        );

        best_k.clear();
        for (int ci = 0; ci < np; ++ci) {
            uint32_t c = cluster_dists[ci].second;
            uint32_t off = offsets_[c];
            uint32_t sz = sizes_[c];
            for (uint32_t j = 0; j < sz; ++j) {
                uint32_t vid = off + j;
                const float* v = vectors_.data() + static_cast<size_t>(vid) * dim_;
                float d = l2_sq(q, v, dim_);
                if (static_cast<int>(best_k.size()) < k) {
                    best_k.push_back({d, vid});
                    if (static_cast<int>(best_k.size()) == k) {
                        std::sort(best_k.begin(), best_k.end());
                    }
                } else if (d < best_k.back().first) {
                    best_k.back() = {d, vid};
                    for (int p = k - 1; p > 0 && best_k[p].first < best_k[p - 1].first; --p) {
                        std::swap(best_k[p], best_k[p - 1]);
                    }
                }
            }
        }

        if (best_k.empty()) {
            if (dst != q) std::memcpy(dst, q, dim_ * sizeof(float));
            continue;
        }

        std::fill(accum.begin(), accum.end(), 0.0f);
        float w_sum = 0.0f;
        for (const auto& item : best_k) {
            float w = 1.0f / (item.first + 1e-6f);
            w = w * w; // stronger pull toward closest matches (matches RVC inverse-sq weighting)
            w_sum += w;
            const float* v = vectors_.data() + static_cast<size_t>(item.second) * dim_;
            for (uint32_t d = 0; d < dim_; ++d) {
                accum[d] += v[d] * w;
            }
        }

        float inv_w = (w_sum > 1e-12f) ? (1.0f / w_sum) : 0.0f;
        for (uint32_t d = 0; d < dim_; ++d) {
            dst[d] = accum[d] * inv_w * index_rate + q[d] * inv_rate;
        }
    }
}

} // namespace mv
