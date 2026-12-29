#pragma once

#include <moderngpu/cta_load_balance.hxx>
#include <moderngpu/cta_reduce.hxx>
#include <moderngpu/cta_scan.hxx>
#include <moderngpu/cta_segreduce.hxx>
#include <moderngpu/cta_segscan.hxx>
#include <moderngpu/memory.hxx>
#include <moderngpu/search.hxx>
#include <moderngpu/transform.hxx>

#include <tmol/utility/nvtx.hh>

namespace tmol {
namespace kinematics {

// The per-thread code for the segmented scan
template <int nt, int vt, typename type_t>
struct cta_lbs_segscan_t {
  typedef mgpu::cta_segscan_t<nt, type_t> segscan_t;
  typedef mgpu::cta_reduce_t<nt, int> reduce_t;  // reduction is over indices

  union storage_t {
    typename segscan_t::storage_t segscan;
    typename reduce_t::storage_t reduce;
    type_t values[nt * vt + 1];
  };

  // Values must be stored in storage.values on entry.
  template <typename op_t, typename output_it>
  MGPU_DEVICE void segscan(
      mgpu::merge_range_t merge_range,
      mgpu::lbs_placement_t placement,
      mgpu::array_t<bool, vt + 1> p,
      int tid,
      int cta,
      type_t init,
      op_t op,
      output_it output,
      type_t* carry_out_values,
      int* carry_out_codes,
      storage_t& storage,
      mgpu::scan_type_t type = mgpu::scan_type_inc) {
    // scan through workunits for this thread
    int cur_item = placement.a_index;
    bool carry_in = false;
    const type_t* a_shared = storage.values - merge_range.a_begin;
    type_t x[vt];
    bool has_head_flag = false;
    int stopindex = nt * vt + 1;
    mgpu::iterate<vt>([&](int i) {
      if (p[i]) {
        // This is a data node, so accumulate and advance the data ID.
        x[i] = a_shared[cur_item++];
        if (carry_in) x[i] = op(x[i - 1], x[i]);
        carry_in = true;
      } else {
        // This is a segment node, so advance the segment ID.
        x[i] = init;
        carry_in = false;
        if (stopindex == nt * vt + 1) {
          stopindex = vt * tid + i;  // thread index
        }
        has_head_flag = true;
      }
    });

    // is there a segment transition in this range?
    bool segment_has_head_flag = __syncthreads_or(has_head_flag);

    // find the first segment start in this cta
    stopindex = reduce_t().reduce(
        tid, stopindex, storage.reduce, nt, mgpu::minimum_t<int>(), false);

    // compute the carry-in for this thread
    bool has_carry_out = p[vt - 1];
    mgpu::segscan_result_t<type_t> result = segscan_t().segscan(
        tid,
        has_head_flag,
        has_carry_out,
        x[vt - 1],
        storage.segscan,
        init,
        op);

    // add carry-in back to each value
    cur_item = placement.a_index;
    carry_in = tid > 0;

    mgpu::iterate<vt>([&](int i) {
      if (p[i]) {
        type_t val;
        if (type == mgpu::scan_type_inc) {
          val = carry_in ? op(result.scan, x[i]) : x[i];
        } else {
          val = i == 0 ? result.scan
                       : (carry_in ? op(result.scan, x[i - 1]) : x[i - 1]);
        }
        output[cur_item] = val;
        cur_item++;
      } else {
        carry_in = false;
      }
    });

    // store the carryout of this scan (thread nt-1)
    if (tid == nt - 1)
      carry_out_values[cta] =
          p[vt - 1] ? (carry_in ? op(result.scan, x[vt - 1]) : x[vt - 1])
                    : init;

    // store when the first input scan stops
    if (tid == 0)
      carry_out_codes[cta] = (stopindex << 1) + segment_has_head_flag;
  }
};

// Recursive CTA spine scan over per-CTA carry-out values and passthrough flags.
template <int nt, typename type_t, typename op_t>
void spine_segreduce(
    type_t* values,
    const int* codes,
    int count,
    type_t* carry_out_values,
    int* carry_out_codes,
    op_t op,
    type_t init,
    mgpu::context_t& context) {
  int num_ctas = mgpu::div_up(count, nt);
  auto k_spine_up = [=] MGPU_DEVICE(int tid, int cta) {
    typedef mgpu::cta_segscan_t<nt, type_t> segscan_t;
    typedef mgpu::cta_reduce_t<nt, int> reduce_t;
    __shared__ union {
      typename segscan_t::storage_t segscan;
      typename reduce_t::storage_t reduce;
    } shared;

    mgpu::range_t tile = mgpu::get_tile(cta, nt, count);
    int gid = tile.begin + tid;
    bool in_range = gid < count;
    type_t value = in_range ? values[gid] : init;
    bool has_head_flag = in_range ? (codes[gid] & 1) : false;

    auto result = segscan_t().segscan(
        tid, has_head_flag, in_range, value, shared.segscan, init, op);
    if (in_range) values[gid] = result.scan;

    int stopindex = reduce_t().reduce(
        tid,
        has_head_flag ? tid : nt + 1,
        shared.reduce,
        min(tile.count(), (int)nt),
        mgpu::minimum_t<int>(),
        false);
    bool segment_has_head_flag = __syncthreads_or(has_head_flag);
    if (tid == nt - 1) carry_out_values[cta] = result.reduction;
    if (tid == 0)
      carry_out_codes[cta] = (stopindex << 1) + segment_has_head_flag;
  };
  mgpu::cta_launch<nt>(k_spine_up, num_ctas, context);

  if (num_ctas > 1) {
    spine_segreduce<nt>(
        carry_out_values,
        carry_out_codes,
        num_ctas,
        &carry_out_values[num_ctas],
        &carry_out_codes[num_ctas],
        op,
        init,
        context);
    auto k_spine_down = [=] MGPU_DEVICE(int tid, int cta) {
      int gid = mgpu::get_tile(cta + 1, nt, count).begin + tid;
      if (tid <= (carry_out_codes[cta + 1] >> 1) && gid < count)
        values[gid] = op(carry_out_values[cta + 1], values[gid]);
    };
    mgpu::cta_launch<nt>(k_spine_down, num_ctas - 1, context);
  }
}

// Multi-CTA segmented scan over load-balanced segments.
// carry_out_data and codes_data need spine space
// sum_{k>=1} ceil((count + num_segments) / (vt * nt^k)), stopping when
// (count + num_segments) / (vt * nt^k) < 1; mp_data needs
// ceil((count + num_segments) / (vt * nt)) + 1 entries.
template <
    typename launch_arg_t = mgpu::empty_t,
    mgpu::scan_type_t scan_type = mgpu::scan_type_inc,
    typename func_t,
    typename segments_it,
    typename output_it,
    typename op_t,
    typename type_t>
void kernel_segscan(
    func_t f,
    int count,
    segments_it segments,
    int num_segments,
    output_it output,
    type_t* carry_out_data,
    int* codes_data,
    int* mp_data,
    op_t op,
    type_t init,
    mgpu::context_t& context) {
  typedef typename mgpu::conditional_typedef_t<
      launch_arg_t,
      mgpu::launch_box_t<
          mgpu::arch_20_cta<128, 11, 8>,
          mgpu::arch_35_cta<128, 7, 5>,
          mgpu::arch_52_cta<128, 11, 8> > >::type_t launch_t;
  NVTXRange _function(__FUNCTION__);

  nvtx_range_push("kernel_segscan::setup");
  mgpu::cta_dim_t cta_dim = launch_t::cta_dim(context);
  int num_ctas = cta_dim.num_ctas(count + num_segments);
  mgpu::load_balance_partitions(
      count, segments, num_segments, cta_dim.nv(), mp_data, context);
  nvtx_range_pop();

  nvtx_range_push("kernel_segscan::upscan");
  auto k_scan = [=] MGPU_DEVICE(int tid, int cta) {
    typedef typename launch_t::sm_ptx params_t;
    enum { nt = params_t::nt, vt = params_t::vt, vt0 = params_t::vt0 };
    typedef mgpu::cta_load_balance_t<nt, vt> load_balance_t;
    typedef cta_lbs_segscan_t<nt, vt, type_t> lbs_segscan_t;

    __shared__ union {
      typename load_balance_t::storage_t lbs;
      typename lbs_segscan_t::storage_t mysegscan;
    } shared;

    auto lbs = load_balance_t().load_balance(
        count, segments, num_segments, tid, cta, mp_data, shared.lbs);

    mgpu::array_t<type_t, vt> strided_values;
    mgpu::strided_iterate<nt, vt, vt0>(
        [&](int i, int j) {
          int index = lbs.merge_range.a_begin + j;
          strided_values[i] = f(index, lbs.segments[i], lbs.ranks[i]);
        },
        tid,
        lbs.merge_range.a_count());

    mgpu::reg_to_shared_strided<nt, vt>(
        strided_values, tid, shared.mysegscan.values);

    mgpu::array_t<bool, vt + 1> merge_bits;
    mgpu::iterate<vt + 1>(
        [&](int i) { merge_bits[i] = 0 != ((1 << i) & lbs.merge_flags); });

    lbs_segscan_t().segscan(
        lbs.merge_range,
        lbs.placement,
        merge_bits,
        tid,
        cta,
        init,
        op,
        output,
        carry_out_data,
        codes_data,
        shared.mysegscan,
        scan_type);
  };
  mgpu::cta_launch<launch_t>(k_scan, num_ctas, context);
  nvtx_range_pop();

  if (num_ctas == 1) return;

  nvtx_range_push("kernel_segscan::spine_scan");
  spine_segreduce<launch_t::nt>(
      carry_out_data,
      codes_data,
      num_ctas,
      &carry_out_data[num_ctas],
      &codes_data[num_ctas],
      op,
      init,
      context);
  nvtx_range_pop();

  nvtx_range_push("kernel_segscan::downscan");
  auto k_finalsweep = [=] MGPU_DEVICE(int tid, int cta) {
    typedef typename launch_t::sm_ptx params_t;
    enum { nt = params_t::nt, vt = params_t::vt };
    typedef mgpu::cta_load_balance_t<nt, vt> load_balance_t;
    __shared__ typename load_balance_t::storage_t lbs_shared;

    auto lbs = load_balance_t().load_balance(
        count, segments, num_segments, tid, cta + 1, mp_data, lbs_shared);
    int seg0 = codes_data[cta + 1] >> 1, cur_item = lbs.placement.a_index;
    mgpu::iterate<vt>([&](int i) {
      if ((((1 << i) & lbs.merge_flags) != 0) && (vt * tid + i < seg0)) {
        output[cur_item] = op(carry_out_data[cta + 1], output[cur_item]);
        cur_item++;
      }
    });
  };
  mgpu::cta_launch<launch_t>(k_finalsweep, num_ctas - 1, context);
  nvtx_range_pop();
}

}  // namespace kinematics
}  // namespace tmol
