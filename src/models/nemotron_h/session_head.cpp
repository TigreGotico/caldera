// src/models/nemotron_h/session_head.cpp - one nemotron_h conversation's logits and what is drawn from them: the copied rows, the
// bias, resampling and log-probabilities.
#include "models/nemotron_h/session.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "models/nemotron_h/kernels/ops.hpp"
#include "models/nemotron_h/model.hpp"
#include "models/nemotron_h/session_scratch.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace basalt::models::nemotron_h {

model::Result NemotronSession::copy_logits(int row, float* out) {
    if (!ran_) return {model::Status::Error, "nemotron_h: no window has run, so there are no logits to read"};
    if (row < 0 || row >= logit_rows_)
        return {model::Status::Error, "nemotron_h: row " + std::to_string(row) + " is outside the last window's " + std::to_string(logit_rows_) + " rows"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(out, rows_ + (size_t) row * n_vocab_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "nemotron_h: the logits copy failed"};
    return {};
}

model::Result NemotronSession::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {};
    const size_t bytes = (size_t) n_vocab_ * sizeof(float);
    if (!d_bias_ && cudaMalloc(reinterpret_cast<void**>(&d_bias_), bytes) != cudaSuccess)
        return {model::Status::Error, "nemotron_h: out of device memory for a logit bias"};
    if (cudaMemcpyAsync(d_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "nemotron_h: the logit bias upload failed"};
    host_bias_.assign(bias, bias + n_vocab_);
    return {};
}

model::Result NemotronSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!ran_) return {model::Status::Error, "nemotron_h: no window has run, so there is nothing to draw again"};
    if (row < 0 || row >= logit_rows_) return {model::Status::Error, "nemotron_h: row " + std::to_string(row) + " is outside the last window"};
    if (allow_mask) {
        const size_t bytes = (((size_t) n_vocab_ + 31u) / 32u) * sizeof(uint32_t);
        if (!d_mask_ && cudaMalloc(reinterpret_cast<void**>(&d_mask_), bytes) != cudaSuccess)
            return {model::Status::Error, "nemotron_h: out of device memory for a grammar mask"};
        if (cudaMemcpyAsync(d_mask_, allow_mask, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "nemotron_h: the grammar mask upload failed"};
    }
    if (bias) {
        const size_t bytes = (size_t) n_vocab_ * sizeof(float);
        if (!d_resample_bias_ && cudaMalloc(reinterpret_cast<void**>(&d_resample_bias_), bytes) != cudaSuccess)
            return {model::Status::Error, "nemotron_h: out of device memory for a resample bias"};
        if (cudaMemcpyAsync(d_resample_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "nemotron_h: the resample bias upload failed"};
    }
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = allow_mask ? d_mask_ : nullptr;
    sp.counter = draws_++;
    kernels::sample_tokens(rows_ + (size_t) row * n_vocab_, 1, n_vocab_, nullptr, 0, sp, pick_, stream_);
    int32_t got = -1;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(&got, pick_, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "nemotron_h: the masked draw failed"};
    token = got;
    return {};
}

model::Result NemotronSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (!ran_ || row0 < 0 || n < 1 || row0 + n > logit_rows_)
        return {model::Status::Error, "nemotron_h: the session keeps the last window's logits only"};
    const size_t scratch = kernels::row_logprobs_scratch_floats(kMaxWindow, n_vocab_);
    if (!lp_ && (cudaMalloc(reinterpret_cast<void**>(&lp_), (scratch + (size_t) kMaxWindow * kernels::kLogprobStride) * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(reinterpret_cast<void**>(&lp_pick_), kMaxWindow * sizeof(int32_t)) != cudaSuccess))
        return {model::Status::Error, "nemotron_h: out of device memory for the log probabilities"};
    float* d_out = lp_ + scratch;
    if (cudaMemcpyAsync(lp_pick_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "nemotron_h: the log probabilities failed"};
    kernels::row_logprobs(rows_ + (size_t) row0 * n_vocab_, n, n_vocab_, lp_pick_, top, d_out, lp_, stream_);
    if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "nemotron_h: the log probabilities failed"};
    return {};
}

void NemotronSession::end_prompt() {
    if (core::ExpertTier* t = model_.tier()) t->grow();
}

}  // namespace basalt::models::nemotron_h
