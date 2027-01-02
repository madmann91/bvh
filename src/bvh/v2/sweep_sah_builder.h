#ifndef BVH_V2_SWEEP_SAH_BUILDER_H
#define BVH_V2_SWEEP_SAH_BUILDER_H

#include "bvh/v2/top_down_sah_builder.h"

#include <stack>
#include <tuple>
#include <algorithm>
#include <optional>
#include <numeric>
#include <cassert>
#include <cstdint>
#include <bit>
#include <utility>

namespace bvh::v2 {

/// Single-threaded top-down builder that partitions primitives based on the Surface
/// Area Heuristic (SAH). Primitives are only sorted once along each axis.
template <typename Node>
class SweepSahBuilder : public TopDownSahBuilder<Node> {
    using typename TopDownSahBuilder<Node>::Scalar;
    using typename TopDownSahBuilder<Node>::Vec;
    using typename TopDownSahBuilder<Node>::BBox;

    using TopDownSahBuilder<Node>::build;
    using TopDownSahBuilder<Node>::config_;
    using TopDownSahBuilder<Node>::bboxes_;

public:
    using typename TopDownSahBuilder<Node>::Config;

    [[nodiscard]] BVH_ALWAYS_INLINE static Bvh<Node> build(
        std::span<const BBox> bboxes,
        std::span<const Vec> centers,
        const Config& config = {})
    {
        return SweepSahBuilder(bboxes, centers, config).build();
    }

protected:
    struct Split {
        size_t pos;
        Scalar cost;
        size_t axis;
    };

    std::vector<uint8_t> marks_;
    std::vector<Scalar> accum_;
    std::vector<size_t> scratch_;
    std::vector<size_t> prim_ids_[Node::dimension];

    /// Maps an IEEE-754 float to an order-preserving unsigned 32-bit key on all non-NaN values
    /// (canonicalizing -0.0f to +0.0f): negative values flip all 32 bits, non-negative values flip
    /// only the sign bit.
    static BVH_ALWAYS_INLINE uint32_t float_to_sortable_u32(float v) {
        uint32_t u = std::bit_cast<uint32_t>(v);
        if (u == 0x80000000u)
            u = 0;
        uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
        return u ^ mask;
    }

    static void radix_sort_float_axis(
        std::span<const Vec> centers,
        size_t axis,
        std::vector<size_t>& dst,
        std::vector<std::pair<uint32_t, size_t>>& buf0,
        std::vector<std::pair<uint32_t, size_t>>& buf1,
        std::vector<size_t>& counts)
    {
        const size_t n = centers.size();
        // 3-pass LSD radix sort splitting 32 bits into 11 + 11 + 10 bits (2048 + 2048 + 1024 buckets).
        static constexpr size_t radix0 = 2048;
        static constexpr size_t radix1 = 2048;
        static constexpr size_t radix2 = 1024;
        std::fill(counts.begin(), counts.end(), size_t{0});
        size_t* c0 = counts.data();
        size_t* c1 = c0 + radix0;
        size_t* c2 = c1 + radix1;

        for (size_t i = 0; i < n; ++i) {
            uint32_t k = float_to_sortable_u32(centers[i][axis]);
            buf0[i] = { k, i };
            ++c0[k & 0x7ffu];
            ++c1[(k >> 11) & 0x7ffu];
            ++c2[k >> 22];
        }

        auto prefix_sum = [] (size_t* c, size_t len) {
            size_t sum = 0;
            for (size_t i = 0; i < len; ++i) {
                size_t cur = c[i];
                c[i] = sum;
                sum += cur;
            }
        };
        prefix_sum(c0, radix0);
        prefix_sum(c1, radix1);
        prefix_sum(c2, radix2);

        for (size_t i = 0; i < n; ++i) {
            const auto entry = buf0[i];
            buf1[c0[entry.first & 0x7ffu]++] = entry;
        }
        for (size_t i = 0; i < n; ++i) {
            const auto entry = buf1[i];
            buf0[c1[(entry.first >> 11) & 0x7ffu]++] = entry;
        }
        dst.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const auto entry = buf0[i];
            dst[c2[entry.first >> 22]++] = entry.second;
        }
    }

    BVH_ALWAYS_INLINE SweepSahBuilder(
        std::span<const BBox> bboxes,
        std::span<const Vec> centers,
        const Config& config)
        : TopDownSahBuilder<Node>(bboxes, centers, config)
    {
        const size_t n = bboxes.size();
        marks_.resize(n);
        accum_.resize(n);
        scratch_.resize(n);
        if constexpr (std::is_same_v<Scalar, float> &&
                      std::numeric_limits<float>::is_iec559 &&
                      sizeof(float) == sizeof(uint32_t))
        {
            static constexpr size_t radix_threshold = 512;
            if (n >= radix_threshold) {
                std::vector<std::pair<uint32_t, size_t>> buf0(n);
                std::vector<std::pair<uint32_t, size_t>> buf1(n);
                std::vector<size_t> counts(2048 + 2048 + 1024);
                for (size_t axis = 0; axis < Node::dimension; ++axis)
                    radix_sort_float_axis(centers, axis, prim_ids_[axis], buf0, buf1, counts);
                return;
            }
        }
        std::vector<std::pair<Scalar, size_t>> keyed(n);
        for (size_t axis = 0; axis < Node::dimension; ++axis) {
            for (size_t i = 0; i < n; ++i)
                keyed[i] = { centers[i][axis], i };
            std::sort(keyed.begin(), keyed.end(), [] (const auto& a, const auto& b) {
                return a.first < b.first;
            });
            prim_ids_[axis].resize(n);
            for (size_t i = 0; i < n; ++i)
                prim_ids_[axis][i] = keyed[i].second;
        }
    }

    std::vector<size_t>& get_prim_ids() override { return prim_ids_[0]; }

    void find_best_split(size_t axis, size_t begin, size_t end, Split& best_split) {
        size_t first_right = begin;
        const auto* prims = prim_ids_[axis].data();

        // Sweep from the right to the left, computing the partial SAH cost
        auto right_bbox = BBox::make_empty();
        for (size_t i = end - 1; i > begin;) {
            static constexpr size_t chunk_size = 32;
            size_t next = i - std::min(i - begin, chunk_size);
            auto right_cost = static_cast<Scalar>(0.);
            for (; i > next; --i) {
                right_bbox.extend(bboxes_[prims[i]]);
                accum_[i] = right_cost = config_.sah.get_leaf_cost(i, end, right_bbox);
            }
            // Every `chunk_size` elements, check that we are not above the maximum cost
            if (right_cost > best_split.cost) {
                first_right = i;
                break;
            }
        }

        // Sweep from the left to the right, computing the full cost
        auto left_bbox = BBox::make_empty();
        for (size_t i = begin; i < first_right; ++i)
            left_bbox.extend(bboxes_[prims[i]]);
        for (size_t i = first_right; i < end - 1; ++i) {
            left_bbox.extend(bboxes_[prims[i]]);
            auto left_cost = config_.sah.get_leaf_cost(begin, i + 1, left_bbox);
            auto cost = left_cost + accum_[i + 1];
            if (cost < best_split.cost)
                best_split = Split { i + 1, cost, axis };
            else if (left_cost > best_split.cost)
                break;
        }
    }

    BVH_ALWAYS_INLINE void mark_primitives(size_t axis, size_t begin, size_t split_pos, size_t end) {
        const auto* prims = prim_ids_[axis].data();
        auto* marks = marks_.data();
        for (size_t i = begin; i < split_pos; ++i) marks[prims[i]] = 1;
        for (size_t i = split_pos; i < end; ++i)   marks[prims[i]] = 0;
    }

    std::optional<size_t> try_split(const BBox& bbox, size_t begin, size_t end) override {
        // Find the best split over all axes
        auto leaf_cost = config_.sah.get_non_split_cost(begin, end, bbox);
        auto best_split = Split { (begin + end + 1) / 2, leaf_cost, 0 };
        for (size_t axis = 0; axis < Node::dimension; ++axis)
            find_best_split(axis, begin, end, best_split);

        // Make sure that the split is good before proceeding with it
        if (best_split.cost >= leaf_cost) {
            if (end - begin <= config_.max_leaf_size)
                return std::nullopt;

            // If the number of primitives is too high, fallback on a split at the
            // median on the largest axis.
            best_split.pos = (begin + end + 1) / 2;
            best_split.axis = bbox.get_diagonal().get_largest_axis();
        }

        // Partition primitives (keeping the order intact so that the next recursive calls do not
        // need to sort primitives again).
        mark_primitives(best_split.axis, begin, best_split.pos, end);
        const auto* marks = marks_.data();
        auto* scratch = scratch_.data();
        for (size_t axis = 0; axis < Node::dimension; ++axis) {
            if (axis == best_split.axis)
                continue;
            auto* prims = prim_ids_[axis].data();
            size_t left = begin;
            size_t right_count = 0;
            for (size_t i = begin; i < end; ++i) {
                const size_t id = prims[i];
                const size_t is_left = marks[id];
                prims[left] = id;
                scratch[right_count] = id;
                left += is_left;
                right_count += is_left ^ 1;
            }
            std::copy_n(scratch, right_count, prims + left);
        }

        return std::make_optional(best_split.pos);
    }
};

} // namespace bvh::v2

#endif
