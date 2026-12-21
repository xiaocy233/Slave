#include "experts.hpp"

namespace qwenedge::native::metal {

void MetalExperts::apply_deferred_stats(Layer &l, const DeferredStats &ds) {
    for (int i = 0; i < ds.count; ++i) {
        const int e = ds.experts[i];
        if (l.lookup[e] >= 0) {
            l.frequency[e] += ds.credits[i];
            l.last_use[e] = l.epoch;
        }
        l.last_routed[e] = l.epoch;
    }
}

void MetalExperts::plan_layer_cache(Layer &l, const int *ids, int map_rows, int credit_rows, bool predict,
                      int prefetch_limit, std::vector<Transfer> &transfers,
                      const int *pinned_list, int n_pinned, int forbid_layer,
                      DeferredStats *deferred, const float *margins,
                      float min_margin) {

    if (!l.pool_ref) {
        l.plan_cache(ids, map_rows, credit_rows, top, total, predict, prefetch_limit, cpu_cap,
                     transfers, pinned_list, n_pinned);
        return;
    }
    transfers.clear();
    if (deferred) deferred->count = 0;
    if (!l.dynamic_cache || map_rows <= 0)
        return;
    SlotPool &sp = *l.pool_ref;

    int votes[1024]{};
    int credit[1024]{};
    int first[1024];
    float best_margin[1024];
    int touched[1024];
    int n_touched = 0;
    int raw_misses = 0;
    const int count = map_rows * top;
    const int credit_count = std::min(map_rows, credit_rows) * top;
    for (int j = 0; j < count; ++j) {
        const int e = ids[j];
        if (e < 0 || e >= total)
            throw std::runtime_error("Invalid Metal expert route: pool_plan layer=" + std::to_string(l.index) + " id=" + std::to_string(e) + " assignment=" + std::to_string(j) + " rows=" + std::to_string(map_rows));
        const float mg = margins ? margins[j] : 0.0f;
        if (votes[e] == 0) {
            first[e] = j;
            best_margin[e] = mg;
            touched[n_touched++] = e;
            if (l.lookup[e] < 0)
                ++raw_misses;
        } else {
            if (mg > best_margin[e]) best_margin[e] = mg;
        }
        ++votes[e];
        if (j < credit_count) {
            if (j < top) credit[e] += 2;
            else ++credit[e];
        }
    }
    for (int ti = 0; ti < n_touched; ++ti) {
        const int e = touched[ti];
        if (votes[e] >= 2 && credit[e] == 0 && first[e] < credit_count)
            credit[e] = votes[e];
    }
    std::sort(touched, touched + n_touched);

    if (!predict) {
        ++l.epoch;
        if (l.epoch > 1 && ((l.epoch - 1) & 7) == 0) {
            for (int e = 0; e < total; ++e)
                l.frequency[e] >>= 1;
        }
    }

    auto record_stats = [&]() {
        if (predict) return;
        if (deferred && n_touched <= 64) {
            int out_n = 0;
            for (int ti = 0; ti < n_touched; ++ti) {
                const int e = touched[ti];
                if (!credit[e]) continue;
                deferred->experts[out_n] = e;
                deferred->credits[out_n] = credit[e];
                ++out_n;
            }
            deferred->count = out_n;
            return;
        }
        for (int ti = 0; ti < n_touched; ++ti) {
            const int e = touched[ti];
            if (!credit[e]) continue;
            if (l.lookup[e] >= 0) {
                l.frequency[e] += credit[e];
                l.last_use[e] = l.epoch;
            }
            l.last_routed[e] = l.epoch;
        }
    };

    // Two-timescale LRFU: fast recency EMA (0.90) + bounded slow frequency EMA (0.995, wt 0.12)
    // paired with a concave log1p Prefill persistent shield (0.55) against PreAttn mispredictions.
    constexpr float lrfu_decay = 0.90f;
    constexpr float lrfu_ds = 0.995f;
    constexpr float lrfu_ws = 0.12f;
    constexpr float lrfu_prior_wt = 0.50f;
    constexpr float lrfu_vwt = 0.40f;
    constexpr float lrfu_persist = 0.55f;

    if (map_rows <= 8 && cpu_cap == 0) {
        auto ensure_lrfu = [&](Layer &ly) {
            if (ly.lrfu_seeded && int(ly.lrfu_score.size()) == total) return;
            ly.lrfu_score.assign(size_t(total), 0.0f);
            ly.lrfu_slow.assign(size_t(total), 0.0f);
            ly.lrfu_prior.assign(size_t(total), 0.0f);
            double sum_pf = 0.0;
            for (size_t e = 0; e < ly.prefill_hits.size() && int(e) < total; ++e)
                sum_pf += double(ly.prefill_hits[e]);
            const double mean_pf = sum_pf > 0.0 ? (sum_pf / double(total)) : 0.0;
            const double cred = std::min(1.0, sum_pf / 8192.0);
            for (int e = 0; e < total; ++e) {
                const double pf_ratio = (mean_pf > 0.0 && size_t(e) < ly.prefill_hits.size())
                                            ? (double(ly.prefill_hits[e]) / mean_pf)
                                            : 0.0;
                const float pr = float(double(lrfu_prior_wt) * pf_ratio);
                if (ly.lookup[e] >= 0) ly.lrfu_score[e] = (mean_pf > 0.0 ? 0.5f : 1.0f) + pr;
                else if (pr > 0.0f) ly.lrfu_score[e] = 0.5f * pr;
                if (lrfu_persist > 0.0f && pf_ratio > 0.0)
                    ly.lrfu_prior[e] = float(double(lrfu_persist) * cred * std::log1p(pf_ratio));
            }
            ly.lrfu_seeded = true;
        };
        ensure_lrfu(l);
        if (!predict) {
            for (int e = 0; e < total; ++e) {
                l.lrfu_score[e] *= lrfu_decay;
                l.lrfu_slow[e] *= lrfu_ds;
            }
            for (int ti = 0; ti < n_touched; ++ti) {
                const int e = touched[ti];
                const float inc = 1.0f + lrfu_vwt * float(votes[e] - 1);
                l.lrfu_score[e] += inc;
                l.lrfu_slow[e] += inc;
            }
        }
        uint8_t pinned[1024]{};
        for (int ti = 0; ti < n_touched; ++ti) {
            const int s = l.lookup[touched[ti]];
            if (s >= 0 && s < 1024) pinned[s] = 1;
        }
        for (int p = 0; p < n_pinned; ++p)
            if (pinned_list[p] >= 0 && pinned_list[p] < 1024) pinned[pinned_list[p]] = 1;
        for (int li : sp.member_layers)
            for (const auto &tr : layers[li]->prefetch_transfers)
                if (tr.slot >= 0 && tr.slot < 1024) pinned[tr.slot] = 1;

        std::vector<int> missing;
        for (int ti = 0; ti < n_touched; ++ti) {
            const int e = touched[ti];
            if (l.lookup[e] >= 0) continue;
            const int row = first[e] / top;
            const int rank = first[e] % top;
            bool keep = true;
            if (predict) {
                if (margins) {
                    keep = (best_margin[e] >= min_margin);
                } else {
                    keep = (votes[e] >= 2 || (row == 0 && rank < 6) || (row == 1 && rank < 3));
                }
            }
            if (predict && !keep) continue;
            missing.push_back(e);
        }
        if (predict) {
            std::sort(missing.begin(), missing.end(), [&](int a, int b) {
                if (margins) {
                    if (best_margin[a] != best_margin[b]) return best_margin[a] > best_margin[b];
                } else {
                    const bool ra0 = (first[a] < top), rb0 = (first[b] < top);
                    if (ra0 != rb0) return ra0 > rb0;
                }
                if (votes[a] != votes[b]) return votes[a] > votes[b];
                if (first[a] % top != first[b] % top) return first[a] % top < first[b] % top;
                return first[a] < first[b];
            });
            missing.resize(std::min(missing.size(), size_t(std::max(0, prefetch_limit))));
        }
        constexpr int pool_floor_lrfu = 64;
        constexpr int max_lend_lrfu = 48;
        for (int li : sp.member_layers) ensure_lrfu(*layers[li]);

        for (int e : missing) {
            int dst = -1;
            for (int s = 0; s < sp.slots_count; ++s) {
                if (!pinned[s] && sp.owners[s].layer < 0) { dst = s; break; }
            }
            if (dst < 0) {
                float best_sc = 1e30f;
                int best_lu = INT_MAX;
                for (int s = 0; s < sp.slots_count; ++s) {
                    if (pinned[s]) continue;
                    const auto ow = sp.owners[s];
                    if (ow.layer < 0) { dst = s; break; }
                    if (ow.layer == forbid_layer) continue;
                    const auto &ol = *layers[ow.layer];
                    if (ow.layer != l.index && ol.owned_slots <= std::max(pool_floor_lrfu, ol.slots_count - max_lend_lrfu))
                        continue;
                    if (predict && ow.layer == l.index && l.epoch > 0 && ol.last_use[ow.expert] >= l.epoch)
                        continue;
                    const float sc = ol.lrfu_score[ow.expert] + lrfu_ws * ol.lrfu_slow[ow.expert] + ol.lrfu_prior[ow.expert];
                    const int lu = ol.last_use[ow.expert];
                    if (sc < best_sc || (sc == best_sc && lu < best_lu)) {
                        best_sc = sc;
                        best_lu = lu;
                        dst = s;
                    }
                }
            }
            if (dst < 0) {
                if (predict) break;
                // Fallback if every non-pinned slot was floor-protected (relax floor on demand only)
                float best_sc = 1e30f;
                for (int s = 0; s < sp.slots_count; ++s) {
                    if (pinned[s]) continue;
                    const auto ow = sp.owners[s];
                    const float sc = ow.layer < 0 ? -1.0f : (layers[ow.layer]->lrfu_score[ow.expert] + lrfu_ws * layers[ow.layer]->lrfu_slow[ow.expert] + layers[ow.layer]->lrfu_prior[ow.expert]);
                    if (sc < best_sc) { best_sc = sc; dst = s; }
                }
            }
            if (dst < 0) continue;
            const auto old = sp.owners[dst];
            if (old.layer >= 0) {
                auto &ol = *layers[old.layer];
                ol.lookup[old.expert] = -1;
                if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
                --ol.owned_slots;
            }
            sp.owners[dst] = {int16_t(l.index), int16_t(e)};
            l.lookup[e] = dst;
            ++l.owned_slots;
            if (!predict) l.last_use[e] = l.epoch;
            pinned[dst] = 1;
            transfers.push_back({e, dst});
        }
        record_stats();
        return;
    }

    if (sp.recycling && map_rows<=8 && cpu_cap==0) {
        auto &arc=*sp.recycling;
        const uint64_t serial=++sp.recycle_serial;
        // Touch all hits first: no demand in this batch may evict a row
        // that another route of the same GPU dispatch is still reading.
        for(int ti=0;ti<n_touched;++ti){const int e=touched[ti];const int slot=l.lookup[e];
            if(slot>=0){
                const auto tracked=arc.find((uint64_t(l.index)<<32)|uint32_t(e));
                if(!tracked || *tracked!=uint32_t(slot))throw std::runtime_error("Expert ARC mapping mismatch: layer="+
                    std::to_string(l.index)+" expert="+std::to_string(e)+" actual="+std::to_string(slot)+
                    " tracked="+std::to_string(tracked?int(*tracked):-1)+" predict="+std::to_string(predict));
                arc.touch(slot,serial,predict || credit[e]==0);
            }
        }
        for(int p=0;p<n_pinned;++p)if(pinned_list[p]>=0)arc.touch(pinned_list[p],serial,true);
        // Prefetch readers can still be writing slots of another member
        // of this pool. Protect their entire pending transfer lists.
        for(int li:sp.member_layers)for(const auto&tr:layers[li]->prefetch_transfers)
            arc.touch(tr.slot,serial,true);
        std::vector<int> missing;
        for(int ti=0;ti<n_touched;++ti){const int e=touched[ti];if(l.lookup[e]>=0)continue;
            const int rank=first[e]%top;
            if(predict && !(votes[e]>=2 || (first[e]<2*top && rank<2)))continue;
            missing.push_back(e);
        }
        if(predict){
            std::sort(missing.begin(),missing.end(),[&](int a,int b){
                if(votes[a]!=votes[b])return votes[a]>votes[b];
                if(first[a]%top!=first[b]%top)return first[a]%top<first[b]%top;
                return first[a]<first[b];});
            missing.resize(std::min(missing.size(),size_t(std::max(0,prefetch_limit))));
        }
        for(int e:missing){
            // Preserve the cold staging allocation contract on a later
            // Prefill. These pins change no recency/frequency ordering.
            for(int slot=0;slot<sp.slots_count;++slot){const auto owner=sp.owners[slot];if(owner.layer<0)continue;
                const auto&ol=*layers[owner.layer];
                const bool floor=owner.layer!=l.index && ol.owned_slots<=std::max(64,ol.slots_count-48);
                const bool previous=predict && owner.layer==l.index && l.epoch>0 && ol.last_use[owner.expert]>=l.epoch;
                if(floor || owner.layer==forbid_layer || previous)arc.touch(slot,serial,true);
            }
            // A one-layer pool can have every slot protected by its
            // previous routes. Speculative prefetch may simply skip it.
            bool available=false;
            for(int slot=0;slot<sp.slots_count;++slot)
                available|=sp.owners[slot].layer<0 || !arc.pinned(slot,serial);
            if(!available && predict)break;
            const bool transient=predict || credit[e]==0;
            const int dst=int(arc.claim((uint64_t(l.index)<<32)|uint32_t(e),serial,transient));
            const auto old=sp.owners[dst];
            if(old.layer>=0){auto&ol=*layers[old.layer];ol.lookup[old.expert]=-1;
                if(ol.gpu_lookup)ol.gpu_lookup[old.expert]=-1;--ol.owned_slots;}
            sp.owners[dst]={int16_t(l.index),int16_t(e)};l.lookup[e]=dst;++l.owned_slots;
            if(credit[e]>0 || predict)l.last_use[e]=l.epoch;
            transfers.push_back({e,dst});
        }
        record_stats();
        return;
    }

    // Fast path: 100% L1 cache hit! Skip scanning sp.owners completely!
    if (raw_misses == 0) {
        record_stats();
        return;
    }

    const int cur_epoch = l.epoch + (predict ? 1 : 0);
    const bool protect_prev = predict && l.epoch > 0;
    const bool allow_cross = (map_rows <= 8);

    l.scratch_victims.clear();
    int cold_victims = 0;
    int free_claimed = 0;
    for (int s = 0; s < sp.slots_count; ++s) {
        if (has_slot(pinned_list, n_pinned, s))
            continue;
        bool in_member_prefetch = false;
        for (int li : sp.member_layers) {
            for (const auto &tr : layers[li]->prefetch_transfers) {
                if (tr.slot == s) {
                    in_member_prefetch = true;
                    break;
                }
            }
            if (in_member_prefetch) break;
        }
        if (in_member_prefetch)
            continue;
        const SlotOwner ow = sp.owners[s];
        if (ow.layer < 0) {
            if (!allow_cross && l.owned_slots + free_claimed >= l.slots_count)
                continue;
            ++free_claimed;
            l.scratch_victims.push_back(s);
            ++cold_victims;
            continue;
        }
        if (ow.layer == l.index) {
            const int e = ow.expert;
            if (!votes[e] && !(protect_prev && l.last_use[e] >= l.epoch)) {
                l.scratch_victims.push_back(s);
                if (l.frequency[e] == 0 && l.last_use[e] == 0)
                    ++cold_victims;
            }
            continue;
        }
        if (!allow_cross || ow.layer == forbid_layer)
            continue;
        const Layer &other = *layers[ow.layer];
        const int min_floor = std::max(64, other.slots_count - 48);
        if (other.owned_slots <= min_floor)
            continue;
        const int e = ow.expert;
        if (other.frequency[e] >= 2 || (other.last_use[e] > 0 && (other.epoch - other.last_use[e]) < 8))
            continue;
        if (predict && (other.frequency[e] > 0 || other.last_use[e] > 0))
            continue;
        l.scratch_victims.push_back(s);
        if (other.frequency[e] == 0 && other.last_use[e] == 0)
            ++cold_victims;
    }

    const int outlier_cap = map_rows <= 8 ? cpu_cap : 0;
    const int skip_outliers = (cold_victims > 0 && !predict) ? 0 : outlier_cap;
    int seen_outliers = 0;

    int misses[1024];
    int num_misses = 0;
    for (int ti = 0; ti < n_touched; ++ti) {
        const int e = touched[ti];
        const int used = votes[e];
        if (!used || l.lookup[e] >= 0) continue;
        const bool recent = l.last_routed[e] > 0 && l.last_routed[e] == cur_epoch - 1;
        if (predict && cpu_cap == 0) {
            const int rank = first[e] % top;
            if (!(used >= 2 || (first[e] < 2 * top && rank < 2)))
                continue;
        }
        const bool high_rank_pred = predict && (first[e] % top) < 3;
        const bool candidate = skip_outliers > 0 && used == 1 && !recent && !high_rank_pred;
        if (candidate && seen_outliers < skip_outliers) {
            ++seen_outliers;
            continue;
        }
        misses[num_misses++] = e;
    }

    const int num_victims = int(l.scratch_victims.size());
    const int loads = std::min(num_victims, predict ? std::min(num_misses, prefetch_limit) : num_misses);
    if (loads > 0) {
        std::partial_sort(misses, misses + loads, misses + num_misses, [&](int a, int b) {
            if (votes[a] != votes[b]) return votes[a] > votes[b];
            if (predict) {
                const int ra = first[a] % top, rb = first[b] % top;
                if (ra != rb) return ra < rb;
            }
            return first[a] < first[b];
        });
        auto slot_rank = [&](int s, int &freq, int &age) {
            const SlotOwner ow = sp.owners[s];
            if (ow.layer < 0) {
                freq = -1;
                age = INT_MAX;
                return;
            }
            const Layer &ol = *layers[ow.layer];
            freq = ol.frequency[ow.expert];
            age = ol.last_use[ow.expert] == 0 ? (INT_MAX / 2) : (ol.epoch - ol.last_use[ow.expert]);
        };
        std::partial_sort(l.scratch_victims.begin(), l.scratch_victims.begin() + loads,
                          l.scratch_victims.end(), [&](int sa, int sb) {
                              int fa, aa, fb, ab;
                              slot_rank(sa, fa, aa);
                              slot_rank(sb, fb, ab);
                              if (fa != fb) return fa < fb;
                              if (aa != ab) return aa > ab;
                              return sa < sb;
                          });

        transfers.reserve(loads);
        for (int k = 0; k < loads; ++k) {
            const int src = misses[k];
            const int dst = l.scratch_victims[k];
            const SlotOwner old = sp.owners[dst];
            if (old.layer >= 0) {
                auto &ol = *layers[old.layer];
                ol.lookup[old.expert] = -1;
                if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
                --ol.owned_slots;
            }
            sp.owners[dst] = {int16_t(l.index), int16_t(src)};
            l.lookup[src] = dst;
            ++l.owned_slots;
            if (credit[src] > 0 || predict)
                l.last_use[src] = l.epoch;
            transfers.push_back({src, dst});
        }
    }

    record_stats();
}

bool MetalExperts::plan_preattn_prefetch(Layer &l, const int *pred_ids, const float *margins, int live,
                                         int max_loads, float min_margin, int forbid_layer) {
    if (!l.dynamic_cache || prefetch_budget <= 0 || max_loads <= 0 || live <= 0) return false;
    l.finish_prefetch_gpu_map();
    plan_layer_cache(l, pred_ids, live, live, /*predict=*/true, max_loads,
                     l.prefetch_transfers, nullptr, 0, forbid_layer, nullptr,
                     margins, min_margin);
    return !l.prefetch_transfers.empty();
}

Layer *MetalExperts::plan_next_prefetch(Layer &l, const int *pred_ids, int live, int max_loads) {
    if (!prefetcher || live <= 0 || max_loads <= 0 || l.index + 1 >= int(layers.size())) return nullptr;

    Layer &next = *layers[l.index + 1];
    if (!next.dynamic_cache || prefetch_budget <= 0) return nullptr;
    next.finish_prefetch_gpu_map();
    plan_layer_cache(next, pred_ids, live, live, /*predict=*/true, max_loads,
                     next.prefetch_transfers, nullptr, 0, /*forbid_layer=*/l.index);
    return next.prefetch_transfers.empty() ? nullptr : &next;
}

void MetalExperts::trigger_next_prefetch(Layer &l, const int *pred_ids, int live, int max_loads) {
    if (Layer *next = plan_next_prefetch(l, pred_ids, live, max_loads))
        prefetcher->submit(*next);
}

void MetalExperts::warm_hot_layer_async(int max_vic, bool free_only, int min_layer) {
    if (!prefetcher || slot_pools.empty()) return;
    if (!prefetcher->is_idle()) return;
    const int n_layers = int(layers.size());
    const int start_cursor = min_layer > 0 ? min_layer : warm_layer_cursor;
    const int max_steps = min_layer > 0 ? (n_layers - min_layer) : n_layers;
    for (int step = 0; step < max_steps; ++step) {
        const int li = (start_cursor + step) % n_layers;
        auto &l = *layers[li];
        if (!l.dynamic_cache || !l.pool_ref || l.prefill_hits.empty()) continue;
        if (free_only && l.is_prefetch_busy()) continue;
        l.finish_prefetch_gpu_map();
        SlotPool &sp = *l.pool_ref;

        // Collect free {-1, -1} slots first, then (when !free_only) this layer's own dead-cold slots.
        int victims[8];
        int n_vic = 0;
        const int cap_vic = std::min(8, max_vic);
        for (int s = 0; s < sp.slots_count && n_vic < cap_vic; ++s) {
            if (sp.owners[s].layer < 0)
                victims[n_vic++] = s;
        }
        if (!free_only) {
            for (int s = 0; s < sp.slots_count && n_vic < cap_vic; ++s) {
                if (sp.owners[s].layer == li) {
                    const int oe = sp.owners[s].expert;
                    if (oe >= 0 && l.frequency[oe] == 0 && l.last_use[oe] == 0 && l.prefill_hits[oe] == 0)
                        victims[n_vic++] = s;
                }
            }
        }
        if (n_vic == 0) continue;

        // Pick top non-resident prompt-hot experts for layer li.
        int cands[256];
        int n_cand = 0;
        for (int e = 0; e < total && n_cand < 256; ++e) {
            if (l.lookup[e] < 0 && l.prefill_hits[e] >= 2)
                cands[n_cand++] = e;
        }
        if (n_cand == 0) continue;

        const int k_load = std::min(n_vic, n_cand);
        std::partial_sort(cands, cands + k_load, cands + n_cand, [&](int a, int b) {
            if (l.prefill_hits[a] != l.prefill_hits[b]) return l.prefill_hits[a] > l.prefill_hits[b];
            return a < b;
        });

        l.prefetch_transfers.clear();
        const int use_epoch = std::max(1, l.epoch);
        for (int k = 0; k < k_load; ++k) {
            const int dst = victims[k];
            const int src = cands[k];
            const SlotOwner old = sp.owners[dst];
            if (l.lrfu_seeded && src < int(l.lrfu_score.size())) {
                l.lrfu_score[src] = std::max(l.lrfu_score[src], 0.5f);
            }
            if (old.layer >= 0) {
                auto &ol = *layers[old.layer];
                ol.lookup[old.expert] = -1;
                if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
                --ol.owned_slots;
            }
            sp.owners[dst] = {int16_t(li), int16_t(src)};
            l.lookup[src] = dst;
            ++l.owned_slots;
            l.frequency[src] = int(std::min<uint32_t>(8, (l.prefill_hits[src] + 3) / 4));
            l.last_use[src] = use_epoch;
            l.prefetch_transfers.push_back({src, dst});
        }
        if (min_layer == 0)
            warm_layer_cursor = (li + 1) % n_layers;
        prefetcher->submit(l);
        return;
    }
}

void MetalExperts::set_prefill_tokens(std::span<const int> tokens) {
    tok_pref.cur_prefill_chunk.assign(tokens.begin(), tokens.end());
    tok_pref.cur_chunk_off.fill(0);
    if (tok_pref.tok_to_idx.empty()) tok_pref.tok_to_idx.assign(262144, -1);
}

void MetalExperts::tok_observe_prefill(int layer, const int *ids, int live) {
    if (layer < kTokPrefMinLayer || layer > kTokPrefMaxLayer || live <= 0 || top != 8) return;
    const int li = layer - kTokPrefMinLayer;
    const int off = tok_pref.cur_chunk_off[li];
    const int n_chunk = int(tok_pref.cur_prefill_chunk.size());
    const int count = std::min(live, std::max(0, n_chunk - off));
    auto &rings = tok_pref.rings[li];
    for (int r = 0; r < count; ++r) {
        const int tok = tok_pref.cur_prefill_chunk[off + r];
        if (tok < 0 || tok >= int(tok_pref.tok_to_idx.size())) continue;
        int32_t idx = tok_pref.tok_to_idx[tok];
        if (idx < 0) {
            if (tok_pref.rings[0].size() >= kTokPrefMaxTracked) continue;
            idx = int32_t(tok_pref.rings[0].size());
            tok_pref.tok_to_idx[tok] = idx;
            for (int k = 0; k < kTokPrefLayers; ++k) tok_pref.rings[k].emplace_back();
        }
        rings[idx].push(ids + r * 8);
    }
    tok_pref.cur_chunk_off[li] += live;
}

void MetalExperts::tok_observe_decode(int layer, const int *ids, int live) {
    if (layer < kTokPrefMinLayer || layer > kTokPrefMaxLayer || live <= 0 || top != 8) return;
    const int li = layer - kTokPrefMinLayer;
    const int n = std::min(live, 8);
    tok_pref.last_dec_live[li] = n;
    std::memcpy(tok_pref.last_dec_ids[li].data(), ids, size_t(n * 8) * sizeof(int));
}

void MetalExperts::commit_verified_tokens(std::span<const int> accepted_tokens) {
    if (accepted_tokens.empty()) return;
    if (tok_pref.tok_to_idx.empty()) tok_pref.tok_to_idx.assign(262144, -1);
    const int n_acc = int(accepted_tokens.size());
    for (int li = 0; li < kTokPrefLayers; ++li) {
        const int lim = std::min(n_acc, tok_pref.last_dec_live[li]);
        auto &rings = tok_pref.rings[li];
        for (int r = 0; r < lim; ++r) {
            const int tok = accepted_tokens[r];
            if (tok < 0 || tok >= int(tok_pref.tok_to_idx.size())) continue;
            int32_t idx = tok_pref.tok_to_idx[tok];
            if (idx < 0) {
                if (tok_pref.rings[0].size() >= kTokPrefMaxTracked) continue;
                idx = int32_t(tok_pref.rings[0].size());
                tok_pref.tok_to_idx[tok] = idx;
                for (int k = 0; k < kTokPrefLayers; ++k) tok_pref.rings[k].emplace_back();
            }
            rings[idx].push(tok_pref.last_dec_ids[li].data() + r * 8);
        }
        tok_pref.last_dec_live[li] = 0;
    }
}

void MetalExperts::prefetch_for_tokens(std::span<const int> tokens, int max_loads) {
    if (!prefetcher || !prefetcher->is_idle() || tokens.empty() || max_loads <= 0 ||
        tok_pref.tok_to_idx.empty())
        return;
    constexpr int min_occ = 2;
    constexpr float min_frac = 0.50f;
    struct Cand { float score; int layer; int expert; };
    std::vector<Cand> cands;
    cands.reserve(32);

    const int n_layers = int(layers.size());
    for (int L = kTokPrefMinLayer; L <= kTokPrefMaxLayer && L < n_layers; ++L) {
        auto &l = *layers[L];
        if (!l.dynamic_cache || !l.pool_ref || l.is_prefetch_busy()) continue;
        l.finish_prefetch_gpu_map();
        const int li = L - kTokPrefMinLayer;
        const auto &rings = tok_pref.rings[li];
        float best_sc[256];
        std::fill_n(best_sc, 256, -1.0f);
        for (size_t row = 0; row < tokens.size(); ++row) {
            const int tok = tokens[row];
            if (tok < 0 || tok >= int(tok_pref.tok_to_idx.size())) continue;
            const int32_t idx = tok_pref.tok_to_idx[tok];
            if (idx < 0 || size_t(idx) >= rings.size()) continue;
            const TokRing &rg = rings[idx];
            if (rg.len < min_occ) continue;
            uint8_t ec[256]{};
            for (int t = 0; t < rg.len; ++t) {
                for (int k = 0; k < 8; ++k) ++ec[rg.ring[t][k]];
            }
            const float inv_len = 1.0f / float(rg.len);
            for (int t = 0; t < rg.len; ++t) {
                for (int k = 0; k < 8; ++k) {
                    const int e = rg.ring[t][k];
                    if (ec[e] == 0) continue;
                    const float frac = float(ec[e]) * inv_len;
                    ec[e] = 0;
                    if (frac >= min_frac && e < total && l.lookup[e] < 0) {
                        const float sc = frac + (row == 0 ? 0.15f : 0.0f) - 0.01f * float(L);
                        if (sc > best_sc[e]) best_sc[e] = sc;
                    }
                }
            }
        }
        for (int e = 0; e < total && e < 256; ++e) {
            if (best_sc[e] >= 0.0f) cands.push_back({best_sc[e], L, e});
        }
    }
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.layer < b.layer;
    });
    if (int(cands.size()) > max_loads) cands.resize(size_t(max_loads));
    // Order selected batch transfers by ascending layer so earliest layers finish first.
    std::stable_sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        return a.layer < b.layer;
    });

    std::vector<Layer *> touched_layers;
    for (const auto &cd : cands) {
        auto &l = *layers[cd.layer];
        if (l.lookup[cd.expert] >= 0) continue;
        SlotPool &sp = *l.pool_ref;
        int dst = -1;
        uint8_t pinned[1024]{};
        for (int li_m : sp.member_layers)
            for (const auto &tr : layers[li_m]->prefetch_transfers)
                if (tr.slot >= 0 && tr.slot < 1024) pinned[tr.slot] = 1;
        for (int s = 0; s < sp.slots_count; ++s) {
            if (!pinned[s] && sp.owners[s].layer < 0) { dst = s; break; }
        }
        if (dst < 0) {
            float best_sc = 1e30f;
            int best_lu = INT_MAX;
            for (int s = 0; s < sp.slots_count; ++s) {
                if (pinned[s]) continue;
                const auto ow = sp.owners[s];
                if (ow.layer < 0) { dst = s; break; }
                const auto &ol = *layers[ow.layer];
                if (ow.layer != l.index && ol.owned_slots <= std::max(64, ol.slots_count - 48)) continue;
                if (ow.layer == l.index && l.epoch > 0 && ol.last_use[ow.expert] >= l.epoch) continue;
                const float sc = (ol.lrfu_seeded && ow.expert < int(ol.lrfu_score.size()))
                                     ? (ol.lrfu_score[ow.expert] + (ol.lrfu_slow.size() == ol.lrfu_score.size() ? 0.12f * ol.lrfu_slow[ow.expert] : 0.0f) + ol.lrfu_prior[ow.expert])
                                     : float(ol.frequency[ow.expert]);
                const int lu = ol.last_use[ow.expert];
                if (sc < best_sc || (sc == best_sc && lu < best_lu)) {
                    best_sc = sc; best_lu = lu; dst = s;
                }
            }
        }
        if (dst < 0) continue;
        const auto old = sp.owners[dst];
        if (old.layer >= 0) {
            auto &ol = *layers[old.layer];
            ol.lookup[old.expert] = -1;
            if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
            --ol.owned_slots;
        }
        sp.owners[dst] = {int16_t(l.index), int16_t(cd.expert)};
        l.lookup[cd.expert] = dst;
        ++l.owned_slots;
        if (l.prefetch_transfers.empty()) touched_layers.push_back(&l);
        l.prefetch_transfers.push_back({cd.expert, dst});
    }
    if (!touched_layers.empty()) {
        prefetcher->submit_batch(std::move(touched_layers));
    }
}

void MetalExperts::place(const qwenedge_callbacks &cb, int round) {
    if (!cb.place) {
        if (round >= 1) warm_hot_layer_async();
        return;
    }
    if (!cap || !slot_pools.empty())
        return;
    for (size_t i = 0; i < layers.size(); ++i) {
        auto &l = *layers[i];
        l.finish_prefetch_gpu_map();
        if (!l.slots_count) continue;
        auto next = l.slots;
        cb.place(cb.user, round, int(i), next.data(), next.size());
        if (next == l.slots)
            continue;
        std::vector<int> lookup(total, -1);
        for (int slot = 0; slot < l.slots_count; ++slot) {
            int id = next[slot];
            if (id == -1) continue;
            if (id < 0 || id >= total || lookup[id] >= 0)
                throw std::runtime_error("Invalid expert slot assignment");
            lookup[id] = slot;
        }
        for (int j = 0; j < l.slots_count; ++j)
            if (next[j] >= 0 && next[j] != l.slots[j])
                for (auto *m : {&l.gate, &l.up, &l.down})
                    m->load_slot(shard_files, next[j], j);
        l.slots.swap(next);
        l.lookup.swap(lookup);
        l.sync_gpu_lookup();
    }
}

} // namespace qwenedge::native::metal
