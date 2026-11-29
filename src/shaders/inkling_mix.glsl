layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) readonly buffer Current { Sample current[]; };
layout(set = 0, binding = 1, std430) readonly buffer Saved { Sample saved[]; };
layout(set = 0, binding = 2, std430) readonly buffer Query { Sample query[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Output { Sample output_state[]; };
layout(push_constant) uniform Params {
    uint hidden;
    uint capacity;
    uint first_token;
    uint blocks;
    uint block_ids[16];
} p;

#include "inkling_reduce.glsl"
#include "inkling_lanes.glsl"

shared float scores[17];
shared float inv_rms;

void main() {
    bool shuffle_scores = can_shuffle(32u);
    uint lane = shuffle_scores ? shuffle_lane() : gl_LocalInvocationID.x;
    uint samples = p.hidden / sample_width;
    uint token = p.first_token + gl_WorkGroupID.x;
    uint src = token * samples;
    uint q = gl_WorkGroupID.y * samples;
    uint dst = (gl_WorkGroupID.y * p.capacity + gl_WorkGroupID.x) * samples;
    uint width = shuffle_scores ? 32u : 64u;
    uint cohorts = 64u / width;

    for (uint b = lane / width; b <= p.blocks; b += cohorts) {
        bool partial = b == p.blocks;
        uint prev = partial ? src : (p.block_ids[b] * p.capacity + token) * samples;
        Sample dot_acc = Sample(0.0), norm_acc = Sample(0.0);
        for (uint i = lane % width; i < samples; i += width) {
            Sample v = partial ? current[prev + i] : saved[prev + i];
            dot_acc = fma(v, query[q + i], dot_acc);
            if (partial) norm_acc = fma(v, v, norm_acc);
        }
        float dp = sum_parts(dot_acc), ss = sum_parts(norm_acc);
        if (shuffle_scores) {
            for (uint delta = 16u; delta != 0u; delta >>= 1u) {
                dp += subgroupShuffleXor(dp, delta);
                if (partial) ss += subgroupShuffleXor(ss, delta);
            }
        } else {
            dp = reduce_sum(dp);
            if (partial) ss = reduce_sum(ss);
        }
        if (lane % width == 0u) {
            float inv = partial ? inversesqrt(ss / float(p.hidden) + 1e-6) : 1.0;
            if (partial) inv_rms = inv;
            scores[b] = dp * inv * inversesqrt(float(p.hidden));
        }
    }
    barrier();
    if (lane == 0u) {
        float mx = scores[0];
        for (uint b = 1u; b <= p.blocks; ++b) mx = max(mx, scores[b]);
        float total = 0.0;
        for (uint b = 0u; b <= p.blocks; ++b) {
            scores[b] = exp(scores[b] - mx);
            total += scores[b];
        }
        for (uint b = 0u; b <= p.blocks; ++b) scores[b] /= total;
    }
    barrier();
    for (uint i = lane; i < samples; i += 64u) {
        Sample v = current[src + i] * inv_rms * scores[p.blocks];
        for (uint b = 0u; b < p.blocks; ++b) {
            uint address = (p.block_ids[b] * p.capacity + token) * samples + i;
            v = fma(saved[address], Sample(scores[b]), v);
        }
        output_state[dst + i] = v;
    }
}
