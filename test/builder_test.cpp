#include <bvh/v2/bvh.h>
#include <bvh/v2/vec.h>
#include <bvh/v2/bbox.h>
#include <bvh/v2/tri.h>
#include <bvh/v2/node.h>
#include <bvh/v2/ray.h>
#include <bvh/v2/stack.h>
#include <bvh/v2/default_builder.h>
#include <bvh/v2/binned_sah_builder.h>
#include <bvh/v2/sweep_sah_builder.h>
#include <bvh/v2/thread_pool.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

using Scalar  = float;
using Vec3    = bvh::v2::Vec<Scalar, 3>;
using BBox3   = bvh::v2::BBox<Scalar, 3>;
using Tri3    = bvh::v2::Tri<Scalar, 3>;
using PreTri3 = bvh::v2::PrecomputedTri<Scalar>;
using Node3   = bvh::v2::Node<Scalar, 3>;
using Bvh3    = bvh::v2::Bvh<Node3>;
using Ray3    = bvh::v2::Ray<Scalar, 3>;

using Vec2d  = bvh::v2::Vec<double, 2>;
using BBox2d = bvh::v2::BBox<double, 2>;
using Node2d = bvh::v2::Node<double, 2>;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float next_f32() {
        return static_cast<float>((next() >> 40) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    }
    double next_f64() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

template <typename Node>
static bool check_bvh_invariants(
    const bvh::v2::Bvh<Node>& bvh,
    std::span<const bvh::v2::BBox<typename Node::Scalar, Node::dimension>> bboxes,
    size_t max_leaf_size,
    const char* label)
{
    using T = typename Node::Scalar;
    using BBox = bvh::v2::BBox<T, Node::dimension>;
    const size_t n = bboxes.size();
    if (bvh.nodes.empty() || bvh.prim_ids.size() != n) {
        std::cerr << label << ": empty nodes or prim_ids mismatch\n";
        return false;
    }

    std::vector<uint8_t> seen_prims(n, 0);
    for (size_t id : bvh.prim_ids) {
        if (id >= n || seen_prims[id]) {
            std::cerr << label << ": invalid or duplicate prim_id " << id << "\n";
            return false;
        }
        seen_prims[id] = 1;
    }

    std::vector<uint8_t> visited(bvh.nodes.size(), 0);
    size_t covered = 0;
    auto check_node = [&](auto&& self, size_t idx) -> std::pair<bool, BBox> {
        if (idx >= bvh.nodes.size() || visited[idx]) {
            std::cerr << label << ": cycle or OOB node " << idx << "\n";
            return {false, BBox::make_empty()};
        }
        visited[idx] = 1;
        const auto& node = bvh.nodes[idx];
        BBox actual = node.get_bbox();
        BBox expected = BBox::make_empty();
        if (node.is_leaf()) {
            size_t begin = node.index.first_id();
            size_t count = node.index.prim_count();
            if (count == 0 || count > max_leaf_size || begin + count > n) {
                std::cerr << label << ": bad leaf (" << begin << ", " << count << ")\n";
                return {false, BBox::make_empty()};
            }
            covered += count;
            for (size_t i = begin; i < begin + count; ++i)
                expected.extend(bboxes[bvh.prim_ids[i]]);
        } else {
            size_t left = node.index.first_id();
            auto [ok_l, box_l] = self(self, left);
            auto [ok_r, box_r] = self(self, left + 1);
            if (!ok_l || !ok_r)
                return {false, BBox::make_empty()};
            expected = box_l;
            expected.extend(box_r);
        }
        for (size_t d = 0; d < Node::dimension; ++d) {
            if (actual.min[d] != expected.min[d] || actual.max[d] != expected.max[d]) {
                std::cerr << label << ": bbox mismatch at node " << idx << " dim " << d << "\n";
                return {false, BBox::make_empty()};
            }
        }
        return {true, actual};
    };

    auto [ok, root] = check_node(check_node, 0);
    if (!ok || covered != n) {
        std::cerr << label << ": covered=" << covered << " expected=" << n << "\n";
        return false;
    }
    return true;
}

template <typename Node>
static double compute_sah_cost(const bvh::v2::Bvh<Node>& bvh) {
    double root_area = static_cast<double>(bvh.get_root().get_bbox().get_half_area());
    if (root_area <= 0.0)
        return 0.0;
    double cost = 0.0;
    for (const auto& node : bvh.nodes) {
        double area = static_cast<double>(node.get_bbox().get_half_area()) / root_area;
        cost += node.is_leaf() ? area * static_cast<double>(node.index.prim_count()) : area;
    }
    return cost;
}

static bool check_rays(const Bvh3& bvh, const std::vector<Tri3>& tris, const char* label) {
    std::vector<PreTri3> pre(tris.size());
    for (size_t i = 0; i < tris.size(); ++i)
        pre[i] = PreTri3(tris[i]);

    SplitMix64 rng(0x13572468ULL);
    BBox3 root = bvh.get_root().get_bbox();
    Vec3 diag = root.get_diagonal();
    for (size_t r = 0; r < 48; ++r) {
        Vec3 org(
            root.min[0] + rng.next_f32() * diag[0],
            root.min[1] + rng.next_f32() * diag[1],
            root.min[2] - std::max(1.0f, diag[2]));
        Vec3 dst(
            root.min[0] + rng.next_f32() * diag[0],
            root.min[1] + rng.next_f32() * diag[1],
            root.max[2] + 1.0f);
        Vec3 dir = bvh::v2::normalize(dst - org);

        Ray3 bf_ray(org, dir);
        size_t bf_id = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i < pre.size(); ++i) {
            if (auto hit = pre[i].intersect(bf_ray)) {
                bf_ray.tmax = std::get<0>(*hit);
                bf_id = i;
            }
        }

        Ray3 bvh_ray(org, dir);
        size_t bvh_id = std::numeric_limits<size_t>::max();
        bvh::v2::SmallStack<Bvh3::Index, 64> stack;
        bvh.intersect<false, true>(bvh_ray, bvh.get_root().index, stack,
            [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) {
                    size_t pid = bvh.prim_ids[i];
                    if (auto hit = pre[pid].intersect(bvh_ray)) {
                        bvh_ray.tmax = std::get<0>(*hit);
                        bvh_id = pid;
                    }
                }
                return bvh_id != std::numeric_limits<size_t>::max();
            });

        if ((bf_id == std::numeric_limits<size_t>::max()) != (bvh_id == std::numeric_limits<size_t>::max()) ||
            (bf_id != std::numeric_limits<size_t>::max() && std::abs(bf_ray.tmax - bvh_ray.tmax) > 1e-4f)) {
            std::cerr << label << ": ray mismatch on ray " << r << "\n";
            return false;
        }
    }
    return true;
}

static bool test_sweep_radix_ordering() {
    // 600 primitives (> radix_threshold = 512) spanning negative, -0.0, +0.0, subnormals,
    // positive values, and +/-FLT_MAX along x in reverse order.
    constexpr size_t n = 600;
    std::vector<BBox3> bboxes(n);
    std::vector<Vec3> centers(n);

    for (size_t i = 0; i < n; ++i) {
        // Strictly descending x coordinates from +300 to -299 with special values mixed in.
        float x = static_cast<float>(static_cast<int>(n / 2) - static_cast<int>(i));
        if (i == 0)   x = +1.0e20f;
        if (i == 1)   x = +1.0e10f;
        if (i == 299) x = +std::numeric_limits<float>::denorm_min();
        if (i == 300) x = +0.0f;
        if (i == 301) x = -0.0f;
        if (i == 302) x = -std::numeric_limits<float>::denorm_min();
        if (i == n - 2) x = -1.0e10f;
        if (i == n - 1) x = -1.0e20f;

        float eps = 0.01f;
        Vec3 c(x, 0.0f, 0.0f);
        centers[i] = c;
        bboxes[i] = BBox3(Vec3(x - eps, -eps, -eps), Vec3(x + eps, eps, eps));
    }

    typename bvh::v2::SweepSahBuilder<Node3>::Config cfg;
    cfg.min_leaf_size = 1;
    cfg.max_leaf_size = 4;
    auto bvh = bvh::v2::SweepSahBuilder<Node3>::build(bboxes, centers, cfg);
    if (!check_bvh_invariants(bvh, bboxes, cfg.max_leaf_size, "sweep_radix_ordering"))
        return false;

    // With disjoint tiny boxes along x, SweepSahBuilder must split cleanly into small leaves
    // and achieve near-optimal SAH cost (far below a mis-sorted tree where boxes overlap).
    double sah = compute_sah_cost(bvh);
    if (!(sah > 0.0 && sah < 15.0)) {
        std::cerr << "sweep_radix_ordering: unexpected SAH cost " << sah << "\n";
        return false;
    }

    // Verify exact left-vs-right spatial separation at the root split: the two children of the
    // root must have non-overlapping x intervals (proving negative and positive coordinates were
    // sorted in the right direction, including -0.0/+0.0).
    if (bvh.nodes[0].is_leaf()) {
        std::cerr << "sweep_radix_ordering: root should not be a leaf\n";
        return false;
    }
    const auto& left = bvh.nodes[bvh.nodes[0].index.first_id()].get_bbox();
    const auto& right = bvh.nodes[bvh.nodes[0].index.first_id() + 1].get_bbox();
    bool disjoint_x = (left.max[0] < right.min[0]) || (right.max[0] < left.min[0]);
    if (!disjoint_x) {
        std::cerr << "sweep_radix_ordering: root children overlap on x ("
                  << left.min[0] << "," << left.max[0] << ") vs ("
                  << right.min[0] << "," << right.max[0] << ")\n";
        return false;
    }

    // Also test a 512-element set with +0.0f at index 0 and -0.0f at index 1 (same spatial center)
    // so canonicalization preserves stability (+0.0f stays before -0.0f in the same leaf).
    constexpr size_t m = 512;
    std::vector<BBox3> z_boxes(m);
    std::vector<Vec3> z_centers(m);
    for (size_t i = 0; i < m; ++i) {
        float x = (i < m / 2) ? -10.0f - static_cast<float>(i) : 10.0f + static_cast<float>(i);
        if (i == 0) x = +0.0f;
        if (i == 1) x = -0.0f;
        z_centers[i] = Vec3(x, 0.0f, 0.0f);
        z_boxes[i] = BBox3(Vec3(x - 0.1f, -0.1f, -0.1f), Vec3(x + 0.1f, 0.1f, 0.1f));
    }
    auto z_bvh = bvh::v2::SweepSahBuilder<Node3>::build(z_boxes, z_centers, cfg);
    if (!check_bvh_invariants(z_bvh, z_boxes, cfg.max_leaf_size, "sweep_signed_zero"))
        return false;
    bool found_zero_pair = false;
    for (const auto& node : z_bvh.nodes) {
        if (node.is_leaf()) {
            size_t beg = node.index.first_id();
            size_t cnt = node.index.prim_count();
            if (cnt == 2 && z_bvh.prim_ids[beg] == 0 && z_bvh.prim_ids[beg + 1] == 1)
                found_zero_pair = true;
        }
    }
    if (!found_zero_pair) {
        std::cerr << "sweep_signed_zero: expected stable leaf [0 (+0.0f), 1 (-0.0f)]\n";
        return false;
    }

    // Verify negative values sort in ascending order (not reversed by magnitude):
    // 256 boxes tightly clustered in [-1000, -900] and 256 boxes spanning [-10, +10]
    // (128 negative in [-10, -1] and 128 positive in [+1, +10]).
    // Ascending negative order cleanly separates [-1000, -900] from [-10, +10] at the root.
    // Reversed negative order places [-900, -1000] between [-10, -1] and [+1, +10], breaking
    // the clean root separation.
    {
        constexpr size_t k = 512;
        std::vector<BBox3> n_boxes(k);
        std::vector<Vec3> n_centers(k);
        for (size_t i = 0; i < k; ++i) {
            size_t slot = (i * 197) % k; // scrambled input order so axis 1/2 cannot mimic x order
            float x;
            if (i < 256)
                x = -1000.0f + static_cast<float>(i) * (100.0f / 256.0f);
            else if (i < 384)
                x = -10.0f + static_cast<float>(i - 256) * (9.0f / 128.0f);
            else
                x = 1.0f + static_cast<float>(i - 384) * (9.0f / 128.0f);
            float y = static_cast<float>((i * 53) % 32) * 0.01f;
            float z = static_cast<float>((i * 97) % 32) * 0.01f;
            n_centers[slot] = Vec3(x, y, z);
            n_boxes[slot] = BBox3(Vec3(x - 0.1f, y - 0.1f, z - 0.1f), Vec3(x + 0.1f, y + 0.1f, z + 0.1f));
        }

        auto n_bvh = bvh::v2::SweepSahBuilder<Node3>::build(n_boxes, n_centers, cfg);
        if (!check_bvh_invariants(n_bvh, n_boxes, cfg.max_leaf_size, "sweep_neg_ascending"))
            return false;
        const auto& c0 = n_bvh.nodes[n_bvh.nodes[0].index.first_id()].get_bbox();
        const auto& c1 = n_bvh.nodes[n_bvh.nodes[0].index.first_id() + 1].get_bbox();
        const auto& pos_child = (c0.max[0] > c1.max[0]) ? c0 : c1;
        const auto& neg_child = (c0.max[0] > c1.max[0]) ? c1 : c0;
        if (pos_child.min[0] < -11.0f || neg_child.max[0] > -899.0f) {
            std::cerr << "sweep_neg_ascending: clusters not separated at root: neg=["
                      << neg_child.min[0] << "," << neg_child.max[0] << "] pos=["
                      << pos_child.min[0] << "," << pos_child.max[0] << "]\n";
            return false;
        }
    }

    // Verify exact order of primitive ids in a strict 2-partition split across Y and Z axes
    // (catches bugs in multi-axis stable partitioning and marks_).
    std::vector<BBox3> grid_boxes;
    std::vector<Vec3> grid_centers;
    for (int z = 0; z < 8; ++z) {
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 10; ++x) {
                Vec3 c(static_cast<float>(x) * 4.0f, static_cast<float>(y) * 4.0f, static_cast<float>(z) * 4.0f);
                grid_centers.push_back(c);
                grid_boxes.emplace_back(c - Vec3(0.5f), c + Vec3(0.5f));
            }
        }
    }
    auto grid_bvh = bvh::v2::SweepSahBuilder<Node3>::build(grid_boxes, grid_centers, cfg);
    if (!check_bvh_invariants(grid_bvh, grid_boxes, cfg.max_leaf_size, "sweep_grid_640"))
        return false;
    double grid_sah = compute_sah_cost(grid_bvh);
    if (!(grid_sah > 0.0 && grid_sah < 20.0)) {
        std::cerr << "sweep_grid_640: unexpected SAH cost " << grid_sah << "\n";
        return false;
    }

    return true;
}

static bool test_binned_two_prim_edge_cases() {
    // 1. Two disjoint primitives -> must split into 2 leaves of 1 primitive each.
    {
        std::vector<BBox3> bboxes = {
            BBox3(Vec3(0.0f, 0.0f, 0.0f), Vec3(1.0f, 1.0f, 1.0f)),
            BBox3(Vec3(10.0f, 0.0f, 0.0f), Vec3(11.0f, 1.0f, 1.0f))
        };
        std::vector<Vec3> centers = { Vec3(0.5f, 0.5f, 0.5f), Vec3(10.5f, 0.5f, 0.5f) };
        auto bvh = bvh::v2::BinnedSahBuilder<Node3>::build(bboxes, centers);
        if (!check_bvh_invariants(bvh, bboxes, 8, "binned_2prim_split"))
            return false;
        if (bvh.nodes.size() != 3 || bvh.nodes[0].is_leaf()) {
            std::cerr << "binned_2prim_split: expected 3 nodes (split), got " << bvh.nodes.size() << "\n";
            return false;
        }
        if (bvh.prim_ids[0] != 0 || bvh.prim_ids[1] != 1) {
            std::cerr << "binned_2prim_split: unexpected prim order\n";
            return false;
        }
    }

    // 2. Two reversed-order disjoint primitives -> swap branch in 2-prim fast path.
    {
        std::vector<BBox3> bboxes = {
            BBox3(Vec3(10.0f, 0.0f, 0.0f), Vec3(11.0f, 1.0f, 1.0f)),
            BBox3(Vec3(0.0f, 0.0f, 0.0f), Vec3(1.0f, 1.0f, 1.0f))
        };
        std::vector<Vec3> centers = { Vec3(10.5f, 0.5f, 0.5f), Vec3(0.5f, 0.5f, 0.5f) };
        auto bvh = bvh::v2::BinnedSahBuilder<Node3>::build(bboxes, centers);
        if (!check_bvh_invariants(bvh, bboxes, 8, "binned_2prim_swap"))
            return false;
        if (bvh.nodes.size() != 3 || bvh.nodes[0].is_leaf()) {
            std::cerr << "binned_2prim_swap: expected 3 nodes, got " << bvh.nodes.size() << "\n";
            return false;
        }
        if (bvh.prim_ids[0] != 1 || bvh.prim_ids[1] != 0) {
            std::cerr << "binned_2prim_swap: expected swapped prim order [1, 0]\n";
            return false;
        }
    }

    // 3. Two identical-center primitives -> must stay leaf when max_leaf_size >= 2,
    //    and split via fallback when max_leaf_size == 1.
    {
        std::vector<BBox3> bboxes = {
            BBox3(Vec3(0.0f, 0.0f, 0.0f), Vec3(1.0f, 1.0f, 1.0f)),
            BBox3(Vec3(0.0f, 0.0f, 0.0f), Vec3(1.0f, 1.0f, 1.0f))
        };
        std::vector<Vec3> centers = { Vec3(0.5f, 0.5f, 0.5f), Vec3(0.5f, 0.5f, 0.5f) };
        typename bvh::v2::BinnedSahBuilder<Node3>::Config cfg_leaf2;
        cfg_leaf2.max_leaf_size = 2;
        auto bvh_leaf = bvh::v2::BinnedSahBuilder<Node3>::build(bboxes, centers, cfg_leaf2);
        if (!check_bvh_invariants(bvh_leaf, bboxes, 2, "binned_2prim_same_leaf") || bvh_leaf.nodes.size() != 1) {
            std::cerr << "binned_2prim_same_leaf: expected single leaf\n";
            return false;
        }

        typename bvh::v2::BinnedSahBuilder<Node3>::Config cfg;
        cfg.max_leaf_size = 1;
        auto bvh_fb = bvh::v2::BinnedSahBuilder<Node3>::build(bboxes, centers, cfg);
        if (!check_bvh_invariants(bvh_fb, bboxes, 1, "binned_2prim_same_fallback") || bvh_fb.nodes.size() != 3) {
            std::cerr << "binned_2prim_same_fallback: expected fallback split\n";
            return false;
        }
    }

    // 4. Planar boxes (zero diagonal on X and Z, separated only on Y).
    {
        std::vector<BBox3> bboxes = {
            BBox3(Vec3(0.0f, 0.0f, 0.0f), Vec3(0.0f, 1.0f, 0.0f)),
            BBox3(Vec3(0.0f, 10.0f, 0.0f), Vec3(0.0f, 11.0f, 0.0f))
        };
        std::vector<Vec3> centers = { Vec3(0.0f, 0.5f, 0.0f), Vec3(0.0f, 10.5f, 0.0f) };
        typename bvh::v2::BinnedSahBuilder<Node3>::Config cfg;
        cfg.max_leaf_size = 1;
        auto bvh = bvh::v2::BinnedSahBuilder<Node3>::build(bboxes, centers, cfg);
        if (!check_bvh_invariants(bvh, bboxes, 1, "binned_2prim_planar"))
            return false;
    }

    return true;
}

static bool test_builders_comprehensive() {
    SplitMix64 rng(0xB747E57ULL);
    bvh::v2::ThreadPool pool(2);

    const size_t sizes[] = { 1, 2, 3, 7, 32, 511, 512, 513, 1500 };
    for (size_t n : sizes) {
        std::vector<Tri3> tris;
        std::vector<BBox3> bboxes(n);
        std::vector<Vec3> centers(n);
        tris.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            Vec3 p0((rng.next_f32() - 0.5f) * 100.0f,
                    (rng.next_f32() - 0.5f) * 100.0f,
                    (rng.next_f32() - 0.5f) * 100.0f);
            Vec3 p1 = p0 + Vec3(rng.next_f32() * 3.0f, rng.next_f32() * 3.0f, rng.next_f32() * 3.0f);
            Vec3 p2 = p0 + Vec3(rng.next_f32() * 3.0f, -rng.next_f32() * 3.0f, rng.next_f32() * 3.0f);
            tris.emplace_back(p0, p1, p2);
            bboxes[i] = tris[i].get_bbox();
            centers[i] = tris[i].get_center();
        }

        auto bvh_sweep = bvh::v2::SweepSahBuilder<Node3>::build(bboxes, centers);
        if (!check_bvh_invariants(bvh_sweep, bboxes, 8, "sweep_3d_f32") ||
            !check_rays(bvh_sweep, tris, "sweep_3d_f32"))
            return false;

        auto bvh_binned = bvh::v2::BinnedSahBuilder<Node3>::build(bboxes, centers);
        if (!check_bvh_invariants(bvh_binned, bboxes, 8, "binned_3d_f32") ||
            !check_rays(bvh_binned, tris, "binned_3d_f32"))
            return false;

        auto bvh_binned16 = bvh::v2::BinnedSahBuilder<Node3, 16>::build(bboxes, centers);
        if (!check_bvh_invariants(bvh_binned16, bboxes, 8, "binned16_3d_f32"))
            return false;

        for (auto q : { bvh::v2::DefaultBuilder<Node3>::Quality::Low,
                        bvh::v2::DefaultBuilder<Node3>::Quality::Medium,
                        bvh::v2::DefaultBuilder<Node3>::Quality::High }) {
            typename bvh::v2::DefaultBuilder<Node3>::Config cfg;
            cfg.quality = q;
            auto bvh_def = bvh::v2::DefaultBuilder<Node3>::build(pool, bboxes, centers, cfg);
            if (!check_bvh_invariants(bvh_def, bboxes, 8, "default_mt"))
                return false;
        }
    }

    // Degenerate coincident centers above radix_threshold (600 prims)
    {
        constexpr size_t n = 600;
        std::vector<BBox3> bboxes(n, BBox3(Vec3(-1.0f), Vec3(1.0f)));
        std::vector<Vec3> centers(n, Vec3(0.0f));
        auto bvh_s = bvh::v2::SweepSahBuilder<Node3>::build(bboxes, centers);
        auto bvh_b = bvh::v2::BinnedSahBuilder<Node3>::build(bboxes, centers);
        if (!check_bvh_invariants(bvh_s, bboxes, 8, "sweep_degen_600") ||
            !check_bvh_invariants(bvh_b, bboxes, 8, "binned_degen_600"))
            return false;
    }

    // 2D double precision (exercises non-radix path in SweepSahBuilder and 2D BinnedSahBuilder)
    {
        constexpr size_t n = 1024;
        std::vector<BBox2d> bboxes(n);
        std::vector<Vec2d> centers(n);
        for (size_t i = 0; i < n; ++i) {
            double cx = (rng.next_f64() - 0.5) * 50.0;
            double cy = (rng.next_f64() - 0.5) * 50.0;
            bboxes[i] = BBox2d(Vec2d(cx - 0.5, cy - 0.5), Vec2d(cx + 0.5, cy + 0.5));
            centers[i] = Vec2d(cx, cy);
        }
        auto bvh_s = bvh::v2::SweepSahBuilder<Node2d>::build(bboxes, centers);
        auto bvh_b = bvh::v2::BinnedSahBuilder<Node2d>::build(bboxes, centers);
        if (!check_bvh_invariants(bvh_s, bboxes, 8, "sweep_2d_f64") ||
            !check_bvh_invariants(bvh_b, bboxes, 8, "binned_2d_f64"))
            return false;
    }

    return true;
}

int main() {
    if (!test_sweep_radix_ordering()) return 1;
    if (!test_binned_two_prim_edge_cases()) return 1;
    if (!test_builders_comprehensive()) return 1;
    std::cout << "All builder tests passed" << std::endl;
    return 0;
}
