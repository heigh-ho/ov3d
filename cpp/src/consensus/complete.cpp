// Geometric completion: attach_unobserved and complete_regions.
#include <algorithm>
#include <utility>

#include "internal.hpp"
#include "ov3d/consensus.hpp"

namespace ov3d {
using namespace consensus_internal;

// attach_unobserved
//   round: every pending leaf u takes the host of the neighbour b of largest contact among those with a host
//          across a safe connection (the lowest leaf index on ties: rows are sorted); all leaves of a round read
//          the hosts of the previous round.
// Observed leaves are their own host.
std::vector<i32> attach_unobserved(const Csr<i64>& contacts, const std::vector<u8>& observed_leaf,
                                   const CsrPattern& safe) {
  const i64 L = static_cast<i64>(observed_leaf.size());
  std::vector<i32> host(static_cast<size_t>(L));
  std::vector<i32> open;  // unobserved leaves waiting for a host, ascending
  for (i64 l = 0; l < L; ++l) {
    host[l] = observed_leaf[l] ? static_cast<i32>(l) : -1;
    if (!observed_leaf[l]) open.push_back(static_cast<i32>(l));
  }
  auto usable = [&](i32 u, i32 b) {  // the connection u - b may carry an attachment
    return std::binary_search(safe.indices.begin() + safe.indptr[u], safe.indices.begin() + safe.indptr[u + 1], b);
  };
  std::vector<std::pair<i32, i32>> assign;  // (leaf, host) of one round
  while (!open.empty()) {
    assign.clear();
    for (const i32 u : open) {
      i64 best = -1;
      for (i64 e = contacts.indptr[u]; e < contacts.indptr[u + 1]; ++e) {
        const i32 b = contacts.indices[e];
        if (host[b] < 0 || !usable(u, b)) continue;
        if (best < 0 || contacts.data[e] > contacts.data[best]) best = e;
      }
      if (best >= 0) assign.emplace_back(u, host[contacts.indices[best]]);
    }
    if (assign.empty()) break;
    for (const auto& a : assign) host[a.first] = a.second;
    open.erase(std::remove_if(open.begin(), open.end(), [&](i32 u) { return host[u] >= 0; }), open.end());
  }
  return host;
}

// complete_regions: every region with the leaves attached to its members (same regions, same order). The regions
// with an attached leaf are completed in parallel, each by one task.
LeafSets complete_regions(const LeafSets& regions, const std::vector<i32>& host, ThreadPool* pool) {
  const i32 L = regions.num_leaves;
  const i64 P = regions.size();
  // The leaves attached to every host leaf (ascending).
  std::vector<i64> ptr(static_cast<size_t>(L) + 1, 0);
  for (i32 l = 0; l < L; ++l)
    if (host[l] >= 0 && host[l] != l) ++ptr[static_cast<size_t>(host[l]) + 1];
  for (i32 l = 0; l < L; ++l) ptr[l + 1] += ptr[l];
  std::vector<i32> child(static_cast<size_t>(ptr[L]));
  {
    std::vector<i64> fill(ptr.begin(), ptr.end() - 1);
    for (i32 l = 0; l < L; ++l)
      if (host[l] >= 0 && host[l] != l) child[fill[host[l]]++] = l;
  }
  std::vector<std::vector<i32>> grown(static_cast<size_t>(P));  // the completed regions that changed
  parallel_for(pool, 0, P, region_grain(pool, P), [&](i64 a, i64 b) {
    for (i64 r = a; r < b; ++r) {
      const Span<const i32> leaves = regions[r];
      std::vector<i32>& row = grown[r];
      for (const i32 l : leaves) row.insert(row.end(), child.begin() + ptr[l], child.begin() + ptr[l + 1]);
      if (row.empty()) continue;
      row.insert(row.end(), leaves.begin(), leaves.end());
      std::sort(row.begin(), row.end());
      row.erase(std::unique(row.begin(), row.end()), row.end());  // an attached leaf may already be a member
    }
  });
  LeafSets out(L);
  out.leaves.reserve(regions.leaves.size() + child.size());
  for (i64 r = 0; r < P; ++r) {
    if (grown[r].empty()) {
      out.push_back(regions[r].data(), regions.count(r));
    } else {
      out.push_back(grown[r]);
    }
  }
  return out;
}

}  // namespace ov3d
